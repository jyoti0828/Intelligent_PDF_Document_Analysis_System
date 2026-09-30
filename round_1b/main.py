import os
import json
import fitz  
from datetime import datetime
from sentence_transformers import SentenceTransformer, util
import re

MODEL_NAME = "multi-qa-MiniLM-L6-cos-v1"
TOP_N_SECTIONS = 5 
TOP_N_SNIPPETS_PER_SECTION = 1 
SENTENCE_WINDOW_SIZE = 2
MIN_FONT_SIZE_FOR_PAGE_TITLE = 14
MIN_TITLE_LENGTH = 5
MAX_TITLE_WORDS = 15

model = SentenceTransformer(MODEL_NAME)

def extract_text_by_page(pdf_path):
    all_pages_data = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc):
            blocks = page.get_text("dict", flags=11)["blocks"]
            blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))

            page_full_text_lines = []
            potential_page_title = None

            for block in blocks:
                if "lines" in block:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            font_size = span["size"]
                            flags = span["flags"]
                            is_bold = bool(flags & 2**4) 

                            if text:
                                page_full_text_lines.append(text)

                                if potential_page_title is None:
                                    words = text.split()
                                    if (font_size >= MIN_FONT_SIZE_FOR_PAGE_TITLE and
                                        is_bold and
                                        len(text) >= MIN_TITLE_LENGTH and
                                        len(words) <= MAX_TITLE_WORDS and
                                        not text.isdigit() and
                                        not re.match(r'^\s*(\d+(\.\d+)*)\s*$', text)):
                                        
                                        if text.isupper() or re.match(r'^[A-Z0-9\.]+\s', text) or text.endswith(':'):
                                            potential_page_title = text

            full_page_text = " ".join(page_full_text_lines)
            
            sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=[.?!])\s+', full_page_text)
            clean_sentences = [s.strip() for s in sentences if s.strip()] 

            all_pages_data.append({
                "page_number": page_num,
                "full_text": full_page_text,
                "potential_title": potential_page_title,
                "all_sentences": clean_sentences 
            })
    return all_pages_data

def rank_sections(docs, task_text):
    all_chunks_for_ranking = []
    for doc in docs:
        for page_data in doc['pages_data']:
            page_num = page_data['page_number']
            potential_page_title = page_data['potential_title']
            full_page_text = page_data['full_text']
            all_page_sentences = page_data['all_sentences']

            for sentence_idx, sentence_text in enumerate(all_page_sentences): 
                if not sentence_text.strip():
                    continue
                all_chunks_for_ranking.append({
                    "document": doc['filename'],
                    "page": page_num,
                    "text": sentence_text, 
                    "potential_page_title": potential_page_title, 
                    "full_page_text": full_page_text, 
                    "all_page_sentences": all_page_sentences, 
                    "sentence_index_on_page": sentence_idx 
                })
    
    chunk_texts = [c['text'] for c in all_chunks_for_ranking]
    embeddings = model.encode(chunk_texts, convert_to_tensor=True)
    task_embedding = model.encode(task_text, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(task_embedding, embeddings)[0]

    for i, score in enumerate(scores):
        all_chunks_for_ranking[i]['score'] = float(score)

    sorted_chunks_full = sorted(all_chunks_for_ranking, key=lambda x: -x['score'])
    
    return sorted_chunks_full[:TOP_N_SECTIONS]

def extract_subsections_with_context(ranked_chunk):
    central_sentence = ranked_chunk['text']
    all_sentences_on_page = ranked_chunk['all_page_sentences']
    sentence_idx = ranked_chunk['sentence_index_on_page']

    start_idx = max(0, sentence_idx - SENTENCE_WINDOW_SIZE)
    end_idx = min(len(all_sentences_on_page), sentence_idx + SENTENCE_WINDOW_SIZE + 1) 

    contextual_sentences = []
    for i in range(start_idx, end_idx):
        if all_sentences_on_page[i] not in contextual_sentences:
            contextual_sentences.append(all_sentences_on_page[i])

    refined_text = " ".join([s for s in contextual_sentences if len(s.strip()) > 10])

    if central_sentence not in refined_text and len(central_sentence.strip()) > 10:
        if refined_text:
            refined_text = central_sentence + " " + refined_text #
        else:
            refined_text = central_sentence 
    elif not refined_text and len(central_sentence.strip()) > 10:
        refined_text = central_sentence

    return [{
        "document": ranked_chunk['document'],
        "refined_text": refined_text.strip(),
        "page_number": ranked_chunk['page']
    }]

def process_documents(input_json_path, input_dir, output_json_path):
    with open(input_json_path, "r", encoding="utf-8") as f:
        input_data = json.load(f)

    docs = []
    for doc_meta in input_data['documents']:
        pdf_path = os.path.join(input_dir, doc_meta['filename'])
        pages_data = extract_text_by_page(pdf_path)
        docs.append({
            "filename": doc_meta['filename'],
            "pages_data": pages_data 
        })

    task = input_data['job_to_be_done']['task']
    top_ranked_chunks = rank_sections(docs, task) 

    extracted_sections = []
    all_subsections = []
    for i, chunk in enumerate(top_ranked_chunks):
        section_title = chunk['potential_page_title'] 
        if not section_title or not section_title.strip():
            section_title = chunk['text'] 
            if len(section_title.split()) > MAX_TITLE_WORDS:
                 section_title = ' '.join(section_title.split()[:MAX_TITLE_WORDS]) + "..."
        
        section_title = re.sub(r'\s+', ' ', section_title).strip() 

        extracted_sections.append({
            "document": chunk['document'],
            "section_title": section_title, 
            "importance_rank": i + 1,
            "page_number": chunk['page']
        })
        
        subs = extract_subsections_with_context(chunk) 
        all_subsections.extend(subs)

    result = {
        "metadata": {
            "input_documents": [d['filename'] for d in input_data['documents']],
            "persona": input_data['persona']['role'],
            "job_to_be_done": task,
            "processing_timestamp": datetime.now().isoformat()
        },
        "extracted_sections": extracted_sections,
        "subsection_analysis": all_subsections
    }

    output_dir = os.path.dirname(output_json_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", required=True, help="Path to input challenge JSON")
    parser.add_argument("--input_dir", required=True, help="Folder with PDF files")
    parser.add_argument("--output", required=True, help="Path to output JSON")
    args = parser.parse_args()

    process_documents(args.input_json, args.input_dir, args.output)