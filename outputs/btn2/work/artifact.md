# Execution contract — BTN2 Nhóm 1

Reference: C:\Users\ADMIN\Downloads\BTN2N.docx
SHA-256: 9568e07b298cedb7893dd926977983e9f332a071ee367ecdb2f4e8291a5d0dce
Evidence: template_meta.json (complete package SHA inventory and per-paragraph/run XML), template.txt, template.pdf, template-render/page-01.png through page-32.png. One section, 32 rendered pages. All page patterns inspected: cover; membership; TOC; introduction; flowing numbered content; DISC illustrations; planning; meeting records; assessment tables; conclusion/references; trailing blank.

## Page system
Letter portrait, 12240 × 15840 twips. Four margins 1440 twips. Header/footer distance 720 twips. Single column, first-page header/footer suppression. First-page twistedLines1 border. Preserve section XML and cover logo/ornament drawings. Preserve footer border and PAGE field. Use actual current pagination, not the reference's old cached page 24.

## Typography and components
Times New Roman. Body 14 pt, justified, source body pattern document.xml body child p183: 1.15 line spacing, 4 pt after. Subheading 16 pt bold, p181: 8 pt before, 5 pt after. Lower subheading 14 pt bold, p182: same spacing. Part heading p54, 16 pt bold italic. Cover: institution 14 pt bold, title/course 20 pt bold, topic 16 pt italic, class 16 pt italic, lecturer/date 14 pt; centered. Clone original run and paragraph properties. Main sections use existing Heading styles with source-derived direct formatting. Keep headings with next paragraph.

Tables derive from original plain black TableGrid membership table and two-column meeting pattern. Fit within 9360 twips; repeat header; prevent rows splitting. Membership retains four columns; assessment retains five with self-assessment label. Long assessment uses source 12 pt pattern to fit, with adequate cell padding. No new decorative colors. Running header keeps red bold italic 12 pt text and original bottom rule; replace two text slots and adjust tab position to fit longer subject.

## Ordered content and editable slots
1. Cover: preserve body children p0–p20, rewrite topic/group/date; remove at most two blank spacing paragraphs to accommodate three-line topic. Preserve drawings and their relationships.
2. Membership: p21/tbl22 cloned; replace all seven rows with Group 1 names, IDs and roles from old report.
3. TOC: retain native TOC field behavior, rebuild cached entries from native Heading 1/2 fields after Word update. Exclude the TOC title from its own entries.
4. Introduction: replace sample with Group 1 subject and 7-member context.
5. Part 1: replace all time-management content with eight-topic KNM.pptx narrative, examples and references.
6. Part 2: preserve 5P/DISC headings and conceptual structure, replace all sample people/screenshots with Group 1 DISC table and assignments.
7. Part 3: retain 5A structure; include explicit SMART subsection as user requested. Keep old report's October 2026 plan as a historical plan, not new deadlines. Adapt 5A to this project.
8. Part 4: replace unrelated debate records with three meeting summaries supported by old report; do not invent clock times, dates, attendance or signatures.
9. Part 5: outcomes and skills, 7-person assessment. User authorized filling scores/feedback: 9.5/10 proposed self-assessment for each member. Add constructive feedback based on recorded roles, clearly proposed for group agreement.
10. Conclusion and references: replace unrelated sample subject and bibliography with KNM topic and its references.

All report prose, sample personal data, all sample screenshots and sample evaluation scores are editable/removable. Intentional cover spacing stays source-derived; repeated empty lines and trailing blank page in sample may be removed because new narrative requires reflow. Document length may change.

## Package preservation
Source inventory in template_meta.json covers every part, byte size and SHA-256. Editable: word/document.xml, word/header1.xml, word/settings.xml (updateFields). Native Word field refresh may modify a temporary QA copy; transplant only refreshed document.xml (TOC/bookmarks) and PAGE cached text into final ZIP. Preserve-only: styles, numbering, theme, fontTable, customXml, media binaries, relationships, content types and all other parts. Obsolete sample images may remain embedded but must not be referenced in visible content. No edits to source files.

## Fidelity gates
Reference SHA unchanged. Section XML unchanged. Cover drawings retained. All preserve-only ZIP members byte-identical. No sample Group 2 names, One4All, time-management subject, debate content, source screenshot, blank evaluation or placeholder visible. SMART includes S/M/A/R/T and all original dates. TOC and page fields refreshed by Word, final file exported read-only and every rendered page inspected. Tables fit margins, headings do not strand, no clipping/overlap/empty trailing page.
