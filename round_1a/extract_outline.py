import fitz
import os
import json
import argparse
import unicodedata
import re
from collections import Counter
from pathlib import Path


def is_metadata_related(line):
    if re.fullmatch(r"(https?://|www\.)\S+", line): return True
    if re.search(r"\b\d{4}\b", line) and re.search(r"\b\d{4}\b", line): return True
    if re.search(r"@\w+\.\w+", line): return True
    if re.fullmatch(r"\+?\d[\d\s\-]{7,}", line): return True
    if len(line) < 5 and not re.search(r"\w{3,}", line): return True
    return False

def is_noise_line(line):
    if re.fullmatch(r"(https?://|www\.)\S+", line): return True
    if re.search(r"@[^\s]+", line): return True
    if re.fullmatch(r"\+?\d[\d\s\-()]+", line): return True
    if re.fullmatch(r"[\u2022\-\u2013\u2014\u25CF\*]+\s?.*", line): return True
    if len(line) < 4 and not any(c.isalpha() for c in line): return True
    if line.lower() in {"repo", "github", "linkedin"}: return True
    if re.match(r"^[\u4e00-\u9fff]{1,2}$", line): return True
    if line.count(":") > 1 and len(line) > 50: return True
    return False

def strip_emojis(text):
    text = unicodedata.normalize("NFKC", text)
    return ''.join(char for char in text if not unicodedata.category(char).startswith("So"))

def is_curriculum_line(line):
    line = line.strip().lower()
    if re.match(r"^\d+\s+(credit|credits|hours|units)\s+of\s+\w+", line):
        return True
    if re.match(r"^\d+\s+(credit|credits|hours|units)\s+\w+", line):
        return True
    subject_terms = {"math", "science", "biology", "physics", "chemistry", "english", "social studies", "history", "economics"}
    for subject in subject_terms:
        if line.endswith(subject):
            return True
    return False

def extract_pdf_text(pdf_path, debug=False):
    doc = fitz.open(pdf_path)
    lines = []
    for page_idx in range(len(doc)):
        page = doc.load_page(page_idx)
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            for ln in block.get("lines", []):
                content, max_size, bold, bboxes = "", 0, False, []
                for span in ln.get("spans", []):
                    segment = strip_emojis(span.get("text", "").strip())
                    if not segment:
                        continue
                    content += segment + " "
                    max_size = max(max_size, span["size"])
                    bold = bold or (span["flags"] & 16) > 0
                    bboxes.append(span["bbox"])
                content = content.strip()
                if content:
                    rect = bboxes[0] if bboxes else [0, 0, 0, 0]
                    lines.append({
                        "page_num": page_idx,
                        "text": content,
                        "font_size": round(max_size, 1),
                        "font_flags": 16 if bold else 0,
                        "bbox": rect,
                        "is_bold": bold
                    })
                    if debug:
                        print(f"PAGE {page_idx}: {lines[-1]}")
    doc.close()
    return lines

def determine_headings(lines, debug=False):
    if not lines:
        return "", []

    lines.sort(key=lambda l: (l["page_num"], l["bbox"][1]))
    font_vals = [round(item["font_size"], 1) for item in lines]
    base_font = Counter(font_vals).most_common(1)[0][0]
    unique_fonts = sorted(set(font_vals), reverse=True)
    title_font = unique_fonts[0]
    heading_fonts = unique_fonts[1:4]

    title_parts = []
    found_title = False
    outline = []
    recorded = set()

    count_by_level = {"H1": 0, "H2": 0, "H3": 0}
    max_headings = {"H1": 5, "H2": 8, "H3": 5}

    for item in lines:
        text = strip_emojis(item["text"].strip())
        font = item["font_size"]
        bold = item["is_bold"]
        short = len(text) < 100
        x_start, y_start = item["bbox"][:2]

        if not text or text in recorded:
            continue
        if is_metadata_related(text) or is_noise_line(text):
            continue
        if re.match(r"Page \d+ of \d+", text, re.IGNORECASE):
            continue
        if is_curriculum_line(text):
            continue
        if re.fullmatch(r"\d+(\.\d+)*\.?", text):
            continue
        if len(text.split()) < 2 and not re.search(r"\w{5,}", text):
            continue

        recorded.add(text)
        if item["page_num"] == 0 and not found_title and font >= title_font - 0.5:
            title_parts.append(text)
            continue
        else:
            found_title = True

        if re.match(r"^\d+\.\d+\.\d+\s", text):
            level = "H3"
        elif re.match(r"^\d+\.\d+\s", text):
            level = "H2"
        elif re.match(r"^\d+\s", text):
            level = "H1"
        elif font == title_font and len(text.split()) >= 3:
            level = "H1"
        elif font in heading_fonts:
            level = "H2"
        elif bold and font >= base_font and short:
            level = "H2"
        elif bold and font >= base_font and len(text.split()) < 10:
            level = "H2"
        else:
            continue

        if level == "H2" and y_start < 100 and x_start < 100:
            level = "H1"
        elif level == "H3" and y_start < 150 and x_start < 150:
            level = "H2"
        elif x_start > 250 or y_start > 600:
            if level == "H1":
                level = "H2"
            elif level == "H2":
                level = "H3"

        if count_by_level[level] >= max_headings[level]:
            continue

        outline.append({
            "level": level,
            "text": text,
            "page": item["page_num"]
        })
        count_by_level[level] += 1

        if debug:
            print(f"[{level}] {text} (font={font:.1f}, bold={bold}, x={x_start:.1f}, y={y_start:.1f})")

    existing_levels = {entry["level"] for entry in outline}
    if "H1" not in existing_levels and outline:
        outline[0]["level"] = "H1"
    if "H2" not in existing_levels and len(outline) > 1:
        outline[1]["level"] = "H2"
    if "H3" not in existing_levels and len(outline) > 2:
        outline[2]["level"] = "H3"

    final_title = "  ".join(title_parts).strip() if title_parts else lines[0]["text"]
    outline = [h for h in outline if h["text"] not in final_title]
    return final_title, outline

def extract_outline(pdf_path, json_path, debug=False):
    blocks = extract_pdf_text(pdf_path, debug)
    doc_title, headings = determine_headings(blocks, debug)
    result = {"title": doc_title, "outline": headings}
    with open(json_path, "w", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(f"Saved: {json_path}")

def main():
    parser = argparse.ArgumentParser(description="Structured Outline Extractor")
    parser.add_argument("--input", "-i", required=True, help="Folder with PDF inputs")
    parser.add_argument("--output", "-o", required=True, help="Folder to write JSON outputs")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    for pdf in input_path.glob("*.pdf"):
        out_file = output_path / (pdf.stem + ".json")
        extract_outline(pdf, out_file, debug=args.debug)

if __name__ == "__main__":
    main()
