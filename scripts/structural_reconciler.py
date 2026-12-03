"""Structural reconciliation for restructured documents.

When a modified document is *restructured* (sections moved around, or existing
content newly wrapped in ``<CustomContent>`` tags), the incremental
section-update path mishandles it: moved sections get duplicated or dropped and
CustomContent tags become unbalanced.  Full re-translation fixes the structure
but throws away the existing translation of every unchanged paragraph.

This module rebuilds the target file in the new HEAD structure while *reusing*
the existing translation for any block whose source (English) content is
unchanged or merely moved.  The AI is invoked only for genuinely modified or
newly added blocks, so translation churn stays proportional to the real change.

The *reuse* unit and the *translation* unit are deliberately decoupled:

* Reuse is decided per **block** (blank-line separated, code fences atomic), so a
  small edit (one changed paragraph, or an added ``<CustomContent>`` tag line)
  leaves adjacent paragraphs, code blocks, and headings reused byte-for-byte.
  Unchanged code blocks are therefore never sent to the AI, which avoids the AI
  mangling them.
* Translation fragments retain their individual splice boundaries, but fragments
  from the same file are grouped into requests targeting at most 200 source
  lines and bounded input/output tokens. Enclosing-section context and prior
  translations are deduplicated per request. Results are matched by stable IDs;
  only missing or invalid fragments are retried separately.

Reuse keying
------------
Blocks are matched between the base and head source by normalized content
(per-line trailing whitespace and trailing blank lines ignored), so a moved or
merely re-wrapped block still matches.  The existing target translation is taken
to be structurally parallel to the base source. When the whole document has the
same block sequence, a matched base block maps to its target translation by
index. If document-level block counts differ, sections are aligned by headings;
unchanged/moved sections are reused whole, and block-level reuse is attempted
inside each changed section whose local source/target block counts still match.
"""

import re
from collections import defaultdict, deque
from difflib import SequenceMatcher

from workflow_logging import file_log_context, thread_safe_print
from file_adder import (
    translate_file_batch, preprocess_added_file_batch_for_heading_anchor_stability,
    repair_suspected_untranslated_tables, prepare_file_translation_request,
)
from fragment_batch_translator import (
    MAX_FRAGMENT_LINES, TranslationFragment, translate_fragments, render_fragments,
)
from svg_preprocessor import strip_svgs, restore_svgs
from product_specific_handler import rewrite_tidb_version_anchors_in_text
from translation_structure_validator import (
    HEADING_RE,
    compare_custom_content_structure,
    compare_heading_structure,
    extract_heading_levels,
    iter_markdown_content_lines,
)


_CUSTOM_CONTENT_LINE_RE = re.compile(r"^</?CustomContent\b[^<>]*>$")
_CUSTOM_CONTENT_TAG_RE = re.compile(r"</?CustomContent\b[^<>]*>")
_FENCE_RE = re.compile(r"^(```|~~~)")
_SPAN_TAG_RE = re.compile(
    r"<(?P<closing>/)?span\b(?P<attrs>[^>]*)>",
    re.IGNORECASE | re.DOTALL,
)
_CLASS_ATTR_RE = re.compile(
    r"\bclass\s*=\s*(['\"])(?P<classes>.*?)\1",
    re.IGNORECASE | re.DOTALL,
)
_VERSION_RE = re.compile(r"(?<![\w.])v?\d+(?:\.\d+){1,3}(?![\w.])", re.IGNORECASE)
_VERSION_MARK_PLACEHOLDER = "__VERSION_MARK_CONTENT__"


def _translation_languages(repo_config):
    """Require explicit languages instead of silently choosing a wrong locale."""
    for key in ("source_language", "target_language"):
        value = repo_config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or empty {key} in translation configuration")
    return repo_config["source_language"], repo_config["target_language"]


def _find_version_mark_span(content):
    """Return the sole balanced ``version-mark`` span in content.

    A small stack is used instead of an ``.*?</span>`` regex so nested spans do
    not truncate the outer version marker and leave unmatched closing tags when
    its inner text is replaced.
    """
    stack = []
    matches = []
    for tag in _SPAN_TAG_RE.finditer(content):
        if not tag.group("closing"):
            class_match = _CLASS_ATTR_RE.search(tag.group("attrs"))
            is_version_mark = bool(
                class_match
                and "version-mark" in class_match.group("classes").split()
            )
            stack.append((tag, is_version_mark))
            continue

        if not stack:
            return None
        opening, is_version_mark = stack.pop()
        if is_version_mark:
            matches.append(
                {
                    "inner": content[opening.end() : tag.start()],
                    "inner_start": opening.end(),
                    "inner_end": tag.start(),
                }
            )

    if stack:
        return None
    return matches[0] if len(matches) == 1 else None


def _replace_span_inner(content, span_match, replacement):
    return (
        content[: span_match["inner_start"]]
        + replacement
        + content[span_match["inner_end"] :]
    )


def _source_version_mark_only_change(head_content, base_content):
    """Describe a source change confined to one version-mark span."""
    if not head_content or not base_content:
        return None

    head_span = _find_version_mark_span(head_content)
    base_span = _find_version_mark_span(base_content)
    if not head_span or not base_span:
        return None
    if head_span["inner"] == base_span["inner"]:
        return None

    head_skeleton = _replace_span_inner(
        head_content, head_span, _VERSION_MARK_PLACEHOLDER
    )
    base_skeleton = _replace_span_inner(
        base_content, base_span, _VERSION_MARK_PLACEHOLDER
    )
    if _normalize_for_match(head_skeleton) != _normalize_for_match(base_skeleton):
        return None

    return {
        "head_inner": head_span["inner"],
        "base_inner": base_span["inner"],
    }


def _version_mark_only_change(head_content, base_content, target_content):
    """Describe a span-only change that can reuse the complete target section.

    The source comparison covers the complete supplied content, so callers can
    safely retain every byte of the existing target outside the span.
    """
    source_change = _source_version_mark_only_change(head_content, base_content)
    target_span = (
        _find_version_mark_span(target_content) if target_content else None
    )
    if not source_change or not target_span:
        return None
    return {
        **source_change,
        "target_inner": target_span["inner"],
        "target_span": target_span,
    }


def _deterministic_version_mark_inner(change):
    """Return a target span with only its version token changed, when safe."""
    base_versions = list(_VERSION_RE.finditer(change["base_inner"]))
    head_versions = list(_VERSION_RE.finditer(change["head_inner"]))
    if len(base_versions) != 1 or len(head_versions) != 1:
        return None

    base_match = base_versions[0]
    head_match = head_versions[0]
    base_skeleton = (
        change["base_inner"][: base_match.start()]
        + _VERSION_MARK_PLACEHOLDER
        + change["base_inner"][base_match.end() :]
    )
    head_skeleton = (
        change["head_inner"][: head_match.start()]
        + _VERSION_MARK_PLACEHOLDER
        + change["head_inner"][head_match.end() :]
    )
    if base_skeleton != head_skeleton:
        return None

    old_version = base_match.group(0)
    new_version = head_match.group(0)
    target_matches = [
        match
        for match in _VERSION_RE.finditer(change["target_inner"])
        if match.group(0) == old_version
    ]
    if len(target_matches) != 1:
        return None
    target_match = target_matches[0]
    return (
        change["target_inner"][: target_match.start()]
        + new_version
        + change["target_inner"][target_match.end() :]
    )


def reconcile_version_mark_only_change(
    head_content,
    base_content,
    target_content,
    ai_client,
    source_language,
    target_language,
    glossary_matcher=None,
    source_mode="",
):
    """Minimally apply a source change confined to a version-mark span.

    For a pure version-token bump, update the token deterministically without
    calling AI. For other span wording changes, translate only the span's inner
    text. In both cases every target byte outside that inner text is retained.
    Return ``None`` when the source change is not span-only or cannot be applied
    safely, allowing the caller to use its normal translation path.
    """
    change = _version_mark_only_change(head_content, base_content, target_content)
    if not change:
        return None

    translated_inner = _deterministic_version_mark_inner(change)
    if translated_inner is None:
        try:
            translated_inner = translate_file_batch(
                change["head_inner"],
                ai_client,
                source_language,
                target_language,
                glossary_matcher=glossary_matcher,
                source_mode=source_mode,
                context_reference=head_content,
                prior_translation_reference=change["target_inner"],
            ).strip()
        except Exception as exc:
            thread_safe_print(
                f"   ⚠️  Reconciler: version-mark span translation failed "
                f"({exc.__class__.__name__}); falling back to normal section translation"
            )
            return None
        # The model receives inner text, not markup. If it nevertheless emits a
        # span or changes a single-line marker into multiple lines, let the
        # caller use the normal guarded path instead of creating invalid HTML.
        if (
            not translated_inner
            or "<span" in translated_inner.lower()
            or "</span>" in translated_inner.lower()
            or ("\n" not in change["head_inner"] and "\n" in translated_inner)
        ):
            return None

    updated = _replace_span_inner(
        target_content,
        change["target_span"],
        translated_inner,
    )
    structure_issue = compare_heading_structure(
        "version-mark target section", target_content, updated
    ) or compare_custom_content_structure(
        "version-mark target section", target_content, updated
    )
    if structure_issue:
        return None
    return updated


def split_into_blocks(content):
    """Split markdown content into ordered, code-fence-aware blocks.

    ``''.join(split_into_blocks(content)) == content`` always holds.  A block is
    a run of consecutive non-blank lines (with fenced code blocks kept atomic)
    together with the blank line(s) that trail it.
    """
    if not content:
        return []

    lines = content.splitlines(keepends=True)
    n = len(lines)

    # Mark which lines are "content" lines. Lines inside a fenced code block are
    # always content (so blank lines inside a fence do not split the block).
    in_fence = False
    fence_delimiter = None
    is_content = [False] * n
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_delimiter = stripped[:3]
            is_content[index] = True
            continue
        if in_fence:
            is_content[index] = True
            if stripped.startswith(fence_delimiter):
                in_fence = False
                fence_delimiter = None
            continue
        is_content[index] = stripped != ""

    # A block starts at a content line whose predecessor is not a content line.
    run_starts = [
        index
        for index in range(n)
        if is_content[index] and (index == 0 or not is_content[index - 1])
    ]
    if not run_starts:
        return [content]

    blocks = []
    if run_starts[0] > 0:
        blocks.append("".join(lines[: run_starts[0]]))
    for position, start in enumerate(run_starts):
        end = run_starts[position + 1] if position + 1 < len(run_starts) else n
        blocks.append("".join(lines[start:end]))
    return blocks


def _normalize_for_match(block):
    """Normalize a block for content equality.

    Strips per-line trailing whitespace and trailing blank lines so that
    whitespace-only and trailing-newline differences do not force a needless
    re-translation, while genuine content changes are still detected.
    """
    normalized = block.replace("\r\n", "\n").replace("\r", "\n")
    stripped_lines = [line.rstrip() for line in normalized.split("\n")]
    while stripped_lines and stripped_lines[-1] == "":
        stripped_lines.pop()
    return "\n".join(stripped_lines)


def _trailing_newlines(block):
    """Return the trailing newline run of a block (separator to the next)."""
    stripped = block.rstrip("\r\n")
    return block[len(stripped):]


def _strip_trailing_newlines(block):
    """Return the block body without its trailing newline run."""
    return block.rstrip("\r\n")


def _block_is_heading(block):
    """Return True when a block's first non-blank line is a markdown heading."""
    return _heading_line_from_block(block) is not None


def _heading_line_from_block(block):
    """Return the first non-blank line when it is a Markdown heading."""
    for line in block.splitlines():
        if line.strip():
            # Keep section splitting identical to structure validation:
            # CommonMark permits up to three leading spaces and ATX headings
            # have at most six levels.
            return line if HEADING_RE.match(line) else None
    return None


def _build_section_context(blocks):
    """Map each block to its enclosing heading-bounded section.

    Returns ``(section_ids, section_source)`` where ``section_ids[i]`` is the
    section id of block ``i`` and ``section_source[sid]`` is the full source text
    of that section.  Blocks before the first heading share section id 0.
    """
    section_ids = []
    current = 0
    for block in blocks:
        if _block_is_heading(block):
            current += 1
        section_ids.append(current)

    section_source = {}
    for block, sid in zip(blocks, section_ids):
        section_source[sid] = section_source.get(sid, "") + block
    return section_ids, section_source


def _build_prior_translation_lookup(base_blocks, target_blocks):
    """Map each base section to its existing target-language translation.

    Returns ``(by_heading, preamble_text)`` where ``by_heading`` maps a section's
    normalized heading text to that section's existing target translation, and
    ``preamble_text`` is the translation of the pre-heading preamble (or None).

    Relies on the base/target block parity already enforced by the caller, so
    ``target_blocks[i]`` is the translation of ``base_blocks[i]``.
    """
    base_section_ids, _ = _build_section_context(base_blocks)

    section_target_parts = {}
    section_heading = {}
    for index, (base_block, sid) in enumerate(zip(base_blocks, base_section_ids)):
        section_target_parts.setdefault(sid, []).append(target_blocks[index])
        if sid not in section_heading:
            heading_line = _heading_line_from_block(base_block)
            section_heading[sid] = (
                _normalize_for_match(heading_line) if heading_line else None
            )

    by_heading = {}
    preamble_text = None
    for sid, parts in section_target_parts.items():
        text = "".join(parts)
        heading = section_heading.get(sid)
        if heading is None:
            preamble_text = text
        else:
            by_heading.setdefault(heading, text)  # first occurrence wins on dupes
    return by_heading, preamble_text


def _is_non_translatable_block(block):
    """Return True for blocks that carry no natural-language text to translate.

    Fenced code blocks and CustomContent-tag-only blocks are emitted verbatim
    rather than sent to the AI: code must never be altered, and tag lines are
    immutable markup.  This protects newly added code/markup blocks (matched
    blocks are already reused without translation).
    """
    non_blank = [line.strip() for line in block.splitlines() if line.strip()]
    if not non_blank:
        return True
    if _FENCE_RE.match(non_blank[0]):
        return True
    return all(_CUSTOM_CONTENT_LINE_RE.match(line) for line in non_blank)


def _split_into_heading_sections(content):
    """Split content into flat heading-led sections while preserving bytes.

    Headings are line-oriented Markdown syntax and do not require a preceding
    blank line. Deriving section boundaries from blank-line blocks therefore
    misses valid headings that immediately follow block quotes or other text.
    Use the same fence-aware heading scan as structure validation, then retain
    block granularity inside each resulting section for translation reuse.
    """
    if not content:
        return []

    lines = content.splitlines(keepends=True)
    heading_starts = [
        line_number - 1
        for line_number, line in iter_markdown_content_lines(content)
        if HEADING_RE.match(line)
    ]
    if not heading_starts:
        return [split_into_blocks(content)]

    section_starts = list(heading_starts)
    if heading_starts[0] > 0:
        section_starts.insert(0, 0)

    sections = []
    for index, start in enumerate(section_starts):
        end = (
            section_starts[index + 1]
            if index + 1 < len(section_starts)
            else len(lines)
        )
        sections.append(split_into_blocks("".join(lines[start:end])))
    return sections


def _protect_custom_content_tags(content):
    """Replace standalone CustomContent tags with immutable placeholders.

    A tag is standalone only when the rest of its line is whitespace. Inline
    tags remain visible to the model because they delimit sentence-level
    conditional content that the model needs to understand and translate
    naturally. The complete reconciled document is still validated against the
    source CustomContent sequence, so an altered inline tag is rejected later.
    """

    def is_standalone(match):
        line_start = content.rfind("\n", 0, match.start()) + 1
        line_end = content.find("\n", match.end())
        if line_end == -1:
            line_end = len(content)
        return (
            not content[line_start : match.start()].strip()
            and not content[match.end() : line_end].strip()
        )

    matches = [
        match
        for match in _CUSTOM_CONTENT_TAG_RE.finditer(content or "")
        if is_standalone(match)
    ]
    if not matches:
        return content, [], [], ""

    nonce = 0
    prefix = f"{{{{{{ .__ai_custom_content_tag_{nonce}_"
    while prefix in content:
        nonce += 1
        prefix = f"{{{{{{ .__ai_custom_content_tag_{nonce}_"

    pieces = []
    tags = []
    placeholders = []
    cursor = 0
    for index, match in enumerate(matches):
        # This deliberately looks like a TiDB doc variable because the shared
        # translation prompt already requires those placeholders to be copied
        # exactly. The synthetic variable is always restored before output.
        placeholder = prefix + f"{index:04d}" + " }}}"
        pieces.extend((content[cursor : match.start()], placeholder))
        tags.append(match.group(0))
        placeholders.append(placeholder)
        cursor = match.end()
    pieces.append(content[cursor:])
    return "".join(pieces), tags, placeholders, prefix


def _restore_markdown_indentation(source_content, translated_content):
    """Restore source-owned horizontal indentation in a translated run.

    Structural reconciliation translates changed Markdown blocks as standalone
    runs. Their leading spaces can be nested-list syntax rather than
    presentation. When source and target line counts match, restore every
    non-blank line's exact prefix. If a translation legitimately changes the
    line count, only the first line can be paired safely, which still repairs
    outer-whitespace stripping without guessing how translated lines align.
    """
    if not source_content or not translated_content:
        return translated_content

    def restore_line(source_line, translated_line):
        source_match = re.match(r"^[ \t]*(?=\S)", source_line)
        translated_match = re.match(r"^[ \t]*(?=\S)", translated_line)
        if not source_match or not translated_match:
            return translated_line
        source_indent = source_match.group(0)
        translated_indent = translated_match.group(0)
        if source_indent == translated_indent:
            return translated_line
        return source_indent + translated_line[translated_match.end() :]

    source_body = _strip_trailing_newlines(source_content)
    translated_body = _strip_trailing_newlines(translated_content)
    translated_trailing_newlines = _trailing_newlines(translated_content)
    source_lines = source_body.splitlines(keepends=True)
    translated_lines = translated_body.splitlines(keepends=True)
    if len(source_lines) == len(translated_lines):
        return (
            "".join(
                restore_line(source_line, translated_line)
                for source_line, translated_line in zip(
                    source_lines,
                    translated_lines,
                )
            )
            + translated_trailing_newlines
        )
    return restore_line(source_content, translated_content)


def _translate_preserving_custom_content(content, *args, **kwargs):
    """Translate text while protecting standalone CustomContent tags.

    Standalone tags are structural boundaries and are hidden behind immutable
    placeholders. Inline tags stay in the translation input because they carry
    sentence-level conditional meaning. Full-document structure validation
    rejects any inline tag that the model changes.
    """
    protected, tags, placeholders, prefix = _protect_custom_content_tags(content)
    translated = translate_file_batch(protected, *args, **kwargs)
    if translated is None:
        # Preserve the translation failure as-is. Reporting a placeholder
        # mutation here would hide the actual API/client failure from callers.
        return None
    if getattr(translated, "partial_reasons", []):
        thread_safe_print("❌ Reconciler: fragment translation is incomplete")
        return None
    translated = _restore_markdown_indentation(protected, translated)
    if not tags:
        return translated

    placeholder_re = re.compile(re.escape(prefix) + r"\d+ \}\}\}")
    if placeholder_re.findall(translated) != placeholders:
        thread_safe_print(
            "   ❌ Reconciler: AI output changed protected CustomContent placeholders"
        )
        return None

    restored = translated
    for placeholder, tag in zip(placeholders, tags):
        restored = restored.replace(placeholder, tag, 1)
    return restored


def _collect_fragments(fragments, source, context="", prior=""):
    """Append new pieces to the per-file ``fragments`` in/out accumulator.

    Return only the newly appended objects, in splice order, so the caller can
    insert those same objects among literal reused text. Split large runs only
    between atomic Markdown blocks, never inside one.
    """
    pieces = []
    current = ""
    for block in split_into_blocks(source):
        if current and len((current + block).splitlines()) > MAX_FRAGMENT_LINES:
            fragment = TranslationFragment(current, context, prior)
            fragments.append(fragment)
            pieces.append(fragment)
            current = ""
        current += block
    if current:
        fragment = TranslationFragment(current, context, prior)
        fragments.append(fragment)
        pieces.append(fragment)
    return pieces


def _resolve_fragments(fragments, ai_client, source_language, target_language,
                       glossary_matcher, source_mode):
    """Batch one file's fragments, retaining all source-owned splice boundaries."""
    prepared = {}

    def prepare(fragment):
        if id(fragment) in prepared:
            return prepared[id(fragment)]
        content = preprocess_added_file_batch_for_heading_anchor_stability(
            fragment.source, source_language, target_language, source_mode=source_mode,
        )
        protected, tags, placeholders, prefix = _protect_custom_content_tags(content)
        protected, svg_map = strip_svgs(protected)
        prepared[id(fragment)] = content, protected, tags, placeholders, prefix, svg_map
        return prepared[id(fragment)]

    def normalize(fragment, text):
        if not isinstance(text, str) or not text.strip() or getattr(text, "partial_reasons", []):
            return None
        if fragment.inline:
            text = text.strip()
            if ("<span" in text.lower() or "</span>" in text.lower()
                    or ("\n" not in fragment.source and "\n" in text)):
                return None
            return text
        source = prepare(fragment)[0]
        if _CUSTOM_CONTENT_TAG_RE.findall(source) != _CUSTOM_CONTENT_TAG_RE.findall(text):
            return None
        text = _restore_markdown_indentation(source, text)
        text = rewrite_tidb_version_anchors_in_text(
            text, source_language, target_language, source_mode=source_mode,
        )
        text = _repair_and_validate_translated_structure(source, text)
        if text is None:
            return None
        if len(text.rstrip().splitlines()) < len(source.rstrip().splitlines()) * 0.6:
            return None
        text, partial = repair_suspected_untranslated_tables(
            source, text, ai_client, source_language=source_language,
            target_language=target_language, glossary_matcher=glossary_matcher,
        )
        if partial:
            return None
        # AI never owns code blocks, even when they occur inside a changed run.
        source_code = [b.rstrip() for b in split_into_blocks(source) if _FENCE_RE.match(b.lstrip())]
        target_code = [b.rstrip() for b in split_into_blocks(text) if _FENCE_RE.match(b.lstrip())]
        if source_code != target_code:
            return None
        return _strip_trailing_newlines(text) + _trailing_newlines(fragment.source)

    def validate(fragment, text):
        _, _, tags, placeholders, prefix, svg_map = prepare(fragment)
        placeholder_re = re.compile(re.escape(prefix) + r"\d+ \}\}\}")
        if placeholder_re.findall(text) != placeholders:
            return None
        for placeholder in svg_map:
            if text.count(placeholder) != prepare(fragment)[1].count(placeholder):
                return None
        text = restore_svgs(text, svg_map)
        for placeholder, tag in zip(placeholders, tags):
            text = text.replace(placeholder, tag, 1)
        return normalize(fragment, text)

    def single(fragment):
        translated = _translate_preserving_custom_content(
            fragment.source, ai_client, source_language, target_language,
            glossary_matcher=glossary_matcher, source_mode=source_mode,
            context_reference=fragment.context,
            prior_translation_reference=fragment.prior,
        )
        return normalize(fragment, translated)

    return translate_fragments(
        fragments, ai_client, source_language, target_language, glossary_matcher,
        lambda fragment: prepare(fragment)[1], validate, single,
        lambda fragment: prepare_file_translation_request(
            _protect_custom_content_tags(fragment.source)[0],
            source_language, target_language, glossary_matcher,
            source_mode, fragment.context, fragment.prior,
        )[0],
    )


def _section_heading_key(section):
    """Return a source-language heading key, or None for a preamble section."""
    for block in section:
        heading_line = _heading_line_from_block(block)
        if heading_line:
            return _normalize_for_match(heading_line)
    return None


def _section_heading_match_key(section):
    """Return a heading key stable across version-token changes only.

    Text such as ``New in`` and ``Deprecated in`` remains part of the key, so
    semantically different markers on otherwise identical headings do not
    collapse into one duplicate-heading group.
    """
    for block in section:
        heading_line = _heading_line_from_block(block)
        if not heading_line:
            continue
        span = _find_version_mark_span(heading_line)
        if span:
            normalized_inner = _VERSION_RE.sub(
                _VERSION_MARK_PLACEHOLDER, span["inner"]
            )
            heading_line = _replace_span_inner(
                heading_line, span, normalized_inner
            )
        return _normalize_for_match(heading_line)
    return None


def _section_heading_span_key(section):
    """Return a heading key ignoring all version-mark inner text."""
    for block in section:
        heading_line = _heading_line_from_block(block)
        if not heading_line:
            continue
        span = _find_version_mark_span(heading_line)
        if span:
            heading_line = _replace_span_inner(
                heading_line, span, _VERSION_MARK_PLACEHOLDER
            )
        return _normalize_for_match(heading_line)
    return None


def _has_version_mark_only_section_change(base_source, head_source):
    """Return True if any matched section changed only its version-mark span."""
    base_sections = _split_into_heading_sections(base_source)
    head_sections = _split_into_heading_sections(head_source)
    matches = _match_head_sections_to_base(base_sections, head_sections)
    for head_index, base_index in matches.items():
        if _source_version_mark_only_change(
            "".join(head_sections[head_index]),
            "".join(base_sections[base_index]),
        ):
            return True
    return False


def _repair_and_validate_translated_structure(source_content, translated_content):
    """Repair heading-level drift and reject non-repairable section output.

    Models occasionally preserve a heading but change ``##`` to ``###``. When
    the heading count is unchanged, restore the source level deterministically
    while retaining the translated title. Missing/extra headings or changed
    CustomContent structure cannot be repaired safely and return ``None``.
    """
    source_levels = extract_heading_levels(source_content)
    translated_headings = []
    for line_number, line in iter_markdown_content_lines(translated_content):
        match = HEADING_RE.match(line)
        if match:
            translated_headings.append((line_number, match))

    if len(source_levels) != len(translated_headings):
        return None

    repaired = translated_content
    translated_levels = [len(match.group(1)) for _, match in translated_headings]
    if source_levels != translated_levels:
        lines = translated_content.splitlines(keepends=True)
        for expected_level, (line_number, match) in zip(
            source_levels, translated_headings
        ):
            line_index = line_number - 1
            line = lines[line_index]
            lines[line_index] = (
                line[: match.start(1)]
                + ("#" * expected_level)
                + line[match.end(1) :]
            )
        repaired = "".join(lines)

    # A heading-bounded section is not an independent CustomContent tree: an
    # opening tag may intentionally precede the heading while its closing tag
    # appears inside this section (or vice versa). Never require CustomContent
    # balance per section. The complete reconciled document is validated after
    # all sections are joined, which is the only scope where balance is valid.
    issue = compare_heading_structure("section", source_content, repaired)
    if issue:
        return None
    return repaired


def _plan_section_blocks(head_blocks, base_blocks, target_blocks, fragments):
    """Plan one changed section while reusing its unchanged blocks.

    ``base_blocks`` and ``target_blocks`` refer to the corresponding existing
    section.  When their local block counts match, unchanged paragraphs are
    reused byte-for-byte.  A local mismatch only falls back to translating this
    one section, never the complete document.
    """
    section_source = "".join(head_blocks)
    base_source = "".join(base_blocks)
    prior_translation = "".join(target_blocks) if target_blocks else None

    change = _version_mark_only_change(section_source, base_source, prior_translation)
    if change:
        inner = _deterministic_version_mark_inner(change)
        if inner is not None:
            updated = _replace_span_inner(prior_translation, change["target_span"], inner)
            return [_strip_trailing_newlines(updated) + _trailing_newlines(section_source)]
        fragment = TranslationFragment(change["head_inner"], section_source,
                                       change["target_inner"], inline=True)
        fragments.append(fragment)
        span = change["target_span"]
        return [prior_translation[:span["inner_start"]], fragment,
                _strip_trailing_newlines(prior_translation[span["inner_end"]:])
                + _trailing_newlines(section_source)]

    if not base_blocks or not target_blocks or len(base_blocks) != len(target_blocks):
        # Without local source/target block parity there is no deterministic,
        # language-independent way to splice individual translated paragraphs:
        # a translator may legitimately merge or split them. Limit the fallback
        # to this section and provide its existing translation for minimal-edit
        # wording, but do not duplicate section_source as read-only context.
        return _collect_fragments(fragments, section_source, prior=prior_translation)

    base_index = defaultdict(deque)
    for base_position, block in enumerate(base_blocks):
        base_index[_normalize_for_match(block)].append(base_position)

    decisions = []
    for head_block in head_blocks:
        matches = base_index.get(_normalize_for_match(head_block))
        if matches:
            base_position = matches.popleft()
            reused_body = _strip_trailing_newlines(target_blocks[base_position])
            decisions.append(("reuse", reused_body + _trailing_newlines(head_block)))
        elif _is_non_translatable_block(head_block):
            decisions.append(("verbatim", head_block))
        else:
            decisions.append(("translate", head_block))

    output = []
    index = 0
    while index < len(decisions):
        kind, payload = decisions[index]
        if kind in ("reuse", "verbatim"):
            output.append(payload)
            index += 1
            continue

        end = index
        while end < len(decisions) and decisions[end][0] == "translate":
            end += 1
        run_source = "".join(head_blocks[index:end])
        output.extend(_collect_fragments(fragments, run_source, section_source, prior_translation))
        index = end

    return output


def _section_similarity_text(section):
    """Return normalized section body text used to disambiguate duplicate headings."""
    if not section:
        return ""
    section_text = "".join(section)
    lines = section_text.splitlines(keepends=True)
    for line_number, line in iter_markdown_content_lines(section_text):
        if HEADING_RE.match(line):
            return _normalize_for_match("".join(lines[line_number:]))
    return _normalize_for_match(section_text)


def _match_head_sections_to_base(base_sections, head_sections):
    """Match HEAD sections to BASE, handling duplicate heading titles safely.

    Exact heading keys are matched first. Duplicate exact headings reserve full
    section matches and then use source-body similarity. Relaxed version-marker
    matching is attempted only for a remaining unambiguous 1:1 pair, preventing
    semantically different or duplicated markers from being cross-paired.
    """
    assignments = {}
    unmatched_head = set(range(len(head_sections)))
    unmatched_base = set(range(len(base_sections)))

    def grouped(indices, sections, key_function):
        result = defaultdict(list)
        for index in sorted(indices):
            result[key_function(sections[index])].append(index)
        return result

    # Phase 1: retain the original exact-heading behavior. Within an exact
    # duplicate group, reserve unchanged sections before similarity matching.
    base_groups = grouped(unmatched_base, base_sections, _section_heading_key)
    head_groups = grouped(unmatched_head, head_sections, _section_heading_key)
    for heading_key, head_indices in head_groups.items():
        base_indices = base_groups.get(heading_key, [])
        if not base_indices:
            continue

        group_head = set(head_indices)
        group_base = set(base_indices)
        for head_index in head_indices:
            head_text = _normalize_for_match("".join(head_sections[head_index]))
            exact_base = next(
                (
                    base_index
                    for base_index in base_indices
                    if base_index in group_base
                    and _normalize_for_match("".join(base_sections[base_index]))
                    == head_text
                ),
                None,
            )
            if exact_base is not None:
                assignments[head_index] = exact_base
                group_head.remove(head_index)
                group_base.remove(exact_base)

        scored_pairs = []
        for head_index in group_head:
            head_body = _section_similarity_text(head_sections[head_index])
            for base_index in group_base:
                base_body = _section_similarity_text(base_sections[base_index])
                score = SequenceMatcher(
                    None, head_body, base_body, autojunk=False
                ).ratio()
                scored_pairs.append((-score, head_index, base_index))

        for _, head_index, base_index in sorted(scored_pairs):
            if head_index not in group_head or base_index not in group_base:
                continue
            assignments[head_index] = base_index
            group_head.remove(head_index)
            group_base.remove(base_index)

        unmatched_head.difference_update(set(head_indices) - group_head)
        unmatched_base.difference_update(set(base_indices) - group_base)

    def match_unambiguous_relaxed(key_function, require_span_only=False):
        base_relaxed = grouped(unmatched_base, base_sections, key_function)
        head_relaxed = grouped(unmatched_head, head_sections, key_function)
        for heading_key, head_indices in head_relaxed.items():
            base_indices = base_relaxed.get(heading_key, [])
            if heading_key is None or len(head_indices) != 1 or len(base_indices) != 1:
                continue
            head_index = head_indices[0]
            base_index = base_indices[0]
            if require_span_only and not _source_version_mark_only_change(
                "".join(head_sections[head_index]),
                "".join(base_sections[base_index]),
            ):
                continue
            assignments[head_index] = base_index
            unmatched_head.remove(head_index)
            unmatched_base.remove(base_index)

    # Phase 2 keeps marker semantics and ignores only version tokens. Phase 3
    # supports non-version wording changes only when the complete section proves
    # that the span inner text is the sole change and the pairing is unique.
    match_unambiguous_relaxed(_section_heading_match_key)
    match_unambiguous_relaxed(
        _section_heading_span_key,
        require_span_only=True,
    )

    return assignments


def _reconcile_by_heading_sections(
    source_file_path,
    head_source,
    base_source,
    existing_target,
    ai_client,
    repo_config,
    glossary_matcher,
    source_mode,
):
    """Reconcile a structurally parallel translation with block-count drift.

    Base and target sections are paired by heading position (their translated
    titles naturally differ). HEAD sections are then matched to base sections
    by exact source headings first. Version-marker matching is relaxed only for
    unambiguous remaining pairs, allowing moved or version-bumped sections to
    retain existing target text without risking duplicate-heading cross-pairs.
    """
    heading_issue = compare_heading_structure(
        source_file_path, base_source, existing_target
    )
    if heading_issue:
        thread_safe_print(
            f"   ⚠️  Reconciler: base/target heading structure mismatch "
            f"({heading_issue.reason}); cannot align sections safely"
        )
        return None

    base_sections = _split_into_heading_sections(base_source)
    target_sections = _split_into_heading_sections(existing_target)
    head_sections = _split_into_heading_sections(head_source)
    if len(base_sections) != len(target_sections):
        thread_safe_print(
            f"   ⚠️  Reconciler: base/target section count mismatch "
            f"({len(base_sections)} vs {len(target_sections)}); cannot align safely"
        )
        return None

    section_matches = _match_head_sections_to_base(base_sections, head_sections)

    source_language, target_language = _translation_languages(repo_config)
    output_sections = []
    fragments = []
    reused_sections = 0
    changed_sections = 0
    new_sections = 0

    for head_index, head_section in enumerate(head_sections):
        base_index = section_matches.get(head_index)
        if base_index is not None:
            base_section = base_sections[base_index]
            target_section = target_sections[base_index]
            if _normalize_for_match("".join(head_section)) == _normalize_for_match(
                "".join(base_section)
            ):
                output_sections.append("".join(target_section))
                reused_sections += 1
            else:
                translated_section = _plan_section_blocks(
                    head_section,
                    base_section,
                    target_section,
                    fragments,
                )
                if translated_section is None:
                    return None
                output_sections.extend(translated_section)
                changed_sections += 1
        else:
            translated_section = _plan_section_blocks(
                head_section,
                [],
                [],
                fragments,
            )
            if translated_section is None:
                return None
            output_sections.extend(translated_section)
            new_sections += 1

    if not _resolve_fragments(fragments, ai_client, source_language, target_language,
                              glossary_matcher, source_mode):
        return None
    reconciled = render_fragments(output_sections)
    thread_safe_print(
        f"   ♻️  Reconciler: reused {reused_sections} unchanged/moved section(s), "
        f"updated {changed_sections} changed section(s), translated "
        f"{new_sections} new section(s)"
    )
    return reconciled


@file_log_context("source_file_path")
def reconcile_added_file(
    source_file_path,
    head_source,
    existing_target,
    ai_client,
    repo_config,
    glossary_matcher=None,
    source_mode="commit",
):
    """Rebuild an existing translation when the source retry predates its creation.

    There is no source BASE to prove any prose unchanged. Translate all HEAD
    prose, using the existing target only as a wording reference. Code and
    ignored localized resource sections remain immutable. Return None on any
    incomplete or structurally invalid result; the caller owns the atomic write.
    """
    if not head_source or existing_target is None:
        return None
    source_language, target_language = _translation_languages(repo_config)

    # These helpers are shared with commit-mode filtering. Import lazily to
    # keep the translation primitive independent of analyzer initialization.
    from diff_analyzer import (
        find_related_resources_resource_card_sections,
        preserve_base_related_resources_resource_card_sections,
        remove_related_resources_resource_card_sections,
        should_ignore_related_resources_resource_card_sections,
    )

    protected_sections = []
    if should_ignore_related_resources_resource_card_sections(
        {"mode": source_mode, "repo_config": repo_config}
    ):
        _, target_sections = remove_related_resources_resource_card_sections(existing_target)
        if target_sections:
            head_source, _ = preserve_base_related_resources_resource_card_sections(
                existing_target, head_source
            )
            if head_source is None:
                return None
            protected_sections = find_related_resources_resource_card_sections(head_source)
        else:
            head_source, _ = remove_related_resources_resource_card_sections(head_source)

    output = []
    fragments = []

    def translate_prose(content):
        for block in split_into_blocks(content):
            if _is_non_translatable_block(block):
                output.append(block)
            else:
                output.extend(_collect_fragments(
                    fragments, block, prior=existing_target,
                ))

    lines = head_source.splitlines(keepends=True)
    start = 0
    for section in protected_sections:
        if section["start"] < start:
            continue
        translate_prose("".join(lines[start:section["start"]]))
        output.append("".join(lines[section["start"]:section["end"]]))
        start = section["end"]
    translate_prose("".join(lines[start:]))

    if not _resolve_fragments(
        fragments, ai_client,
        source_language, target_language,
        glossary_matcher, source_mode,
    ):
        return None
    translated = render_fragments(output)
    if (compare_custom_content_structure(source_file_path, head_source, translated)
            or compare_heading_structure(source_file_path, head_source, translated)):
        return None
    return translated


@file_log_context("source_file_path")
def reconcile_restructured_file(
    source_file_path,
    head_source,
    base_source,
    existing_target,
    ai_client,
    repo_config,
    glossary_matcher=None,
    source_mode="",
):
    """Rebuild the target translation for a restructured file with reuse.

    Returns the reconciled target content as a string, or ``None`` when
    reconciliation preconditions are not met or the output fails a structure
    self-check against ``head_source``. The caller decides whether a missing
    target can use full translation or an existing target must be preserved.
    """
    if not head_source or not base_source or not existing_target:
        return None

    base_blocks = split_into_blocks(base_source)
    target_blocks = split_into_blocks(existing_target)
    head_blocks = split_into_blocks(head_source)

    # Prefer exact block parity because it supports byte-for-byte reuse at the
    # finest granularity.  Translation files often have harmless paragraph or
    # blank-line drift, though; in that case align heading sections instead of
    # falling back to a destructive full-file translation.
    block_mismatch = len(base_blocks) != len(target_blocks)
    version_mark_only_change = (
        not block_mismatch
        and _has_version_mark_only_section_change(base_source, head_source)
    )
    if block_mismatch or version_mark_only_change:
        if block_mismatch:
            thread_safe_print(
                f"   ⚠️  Reconciler: base/target block count mismatch "
                f"({len(base_blocks)} vs {len(target_blocks)}); aligning by heading section"
            )
        else:
            thread_safe_print(
                "   ♻️  Reconciler: version-mark-only heading change; aligning "
                "by section for a minimal update"
            )
        reconciled = _reconcile_by_heading_sections(
            source_file_path,
            head_source,
            base_source,
            existing_target,
            ai_client,
            repo_config,
            glossary_matcher,
            source_mode,
        )
        if reconciled is None:
            return None

        issue = compare_custom_content_structure(
            source_file_path, head_source, reconciled
        ) or compare_heading_structure(source_file_path, head_source, reconciled)
        if issue:
            detail = f": {issue.first_difference}" if issue.first_difference else ""
            thread_safe_print(
                f"   ⚠️  Reconciler: section-aligned output failed structure "
                f"self-check ({issue.reason}{detail})"
            )
            return None
        return reconciled

    source_language, target_language = _translation_languages(repo_config)

    section_ids, section_source = _build_section_context(head_blocks)

    # Heading key per head section, so each section can be matched to its base
    # counterpart's existing translation for minimal-edit reuse of wording.
    head_section_heading = {}
    for block, sid in zip(head_blocks, section_ids):
        if sid not in head_section_heading:
            heading_line = _heading_line_from_block(block)
            head_section_heading[sid] = (
                _normalize_for_match(heading_line) if heading_line else None
            )
    prior_by_heading, prior_preamble = _build_prior_translation_lookup(
        base_blocks, target_blocks
    )

    def prior_translation_for(sid):
        heading = head_section_heading.get(sid)
        if heading is None:
            return prior_preamble
        return prior_by_heading.get(heading)

    # Index base blocks by normalized source content; a deque per key handles
    # duplicate content (consume one occurrence per match, in order).
    base_index = defaultdict(deque)
    for base_position, block in enumerate(base_blocks):
        base_index[_normalize_for_match(block)].append(base_position)

    # First pass: decide per block whether to reuse, keep verbatim, or translate.
    # ('reuse', text) | ('verbatim', text) | ('translate', source_block)
    decisions = []
    for head_block in head_blocks:
        matches = base_index.get(_normalize_for_match(head_block))
        if matches:
            base_position = matches.popleft()
            reused_body = _strip_trailing_newlines(target_blocks[base_position])
            decisions.append(("reuse", reused_body + _trailing_newlines(head_block)))
        elif _is_non_translatable_block(head_block):
            # New code / markup block: keep it exactly as in HEAD source.
            decisions.append(("verbatim", head_block))
        else:
            decisions.append(("translate", head_block))

    # Collect splice points first, then translate the file's disjoint runs in
    # bounded requests with deduplicated section context.
    reused_count = sum(1 for kind, _ in decisions if kind == "reuse")
    verbatim_count = sum(1 for kind, _ in decisions if kind == "verbatim")
    translated_count = 0
    run_count = 0
    output_blocks = []
    fragments = []

    index = 0
    total = len(head_blocks)
    while index < total:
        kind, payload = decisions[index]
        if kind in ("reuse", "verbatim"):
            output_blocks.append(payload)
            index += 1
            continue

        # Gather a run of consecutive translatable blocks in the same section.
        section_id = section_ids[index]
        end = index
        while (
            end < total
            and decisions[end][0] == "translate"
            and section_ids[end] == section_id
        ):
            end += 1

        run_source = "".join(head_blocks[index:end])
        output_blocks.extend(_collect_fragments(
            fragments, run_source, section_source.get(section_id),
            prior_translation_for(section_id),
        ))
        translated_count += end - index
        run_count += 1
        index = end

    if not _resolve_fragments(fragments, ai_client, source_language, target_language,
                              glossary_matcher, source_mode):
        return None
    reconciled = render_fragments(output_blocks)

    thread_safe_print(
        f"   ♻️  Reconciler: reused {reused_count} block(s), "
        f"translated {translated_count} block(s) from {run_count} source run(s), "
        f"kept {verbatim_count} code/markup block(s) verbatim"
    )

    # Structure self-check against HEAD. The caller applies the safe policy for
    # a declined reconciliation.
    issue = compare_custom_content_structure(
        source_file_path, head_source, reconciled
    ) or compare_heading_structure(source_file_path, head_source, reconciled)
    if issue:
        detail = f": {issue.first_difference}" if issue.first_difference else ""
        thread_safe_print(
            f"   ⚠️  Reconciler: output failed structure self-check "
            f"({issue.reason}{detail}); reconciliation declined"
        )
        return None

    return reconciled
