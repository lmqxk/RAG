import os
import glob
import time
import shutil
import argparse
from pathlib import Path

# 
try:
    from markitdown import MarkItDown
    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False

#  pdfplumber 
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

#  pymupdf4llm 
try:
    import pymupdf4llm
    PYMUPDF4LLM_AVAILABLE = True
except ImportError:
    PYMUPDF4LLM_AVAILABLE = False

if not PDFPLUMBER_AVAILABLE and not MARKITDOWN_AVAILABLE and not PYMUPDF4LLM_AVAILABLE:
    print(" ")
    print("  pymupdf4llm:  pip install pymupdf4llm  ()")
    print("  pdfplumber:    pip install pdfplumber")
    print("  markitdown:    pip install markitdown\n")
    exit(1)

class DataPreprocessor:
    """
     (ETL Pipeline)
     /data/ PDFWordExcelPPT 
     Markdown  /dataset/ 
     /dataset/  /data/ 
    """
    
    def __init__(self, raw_dir: str = "data", output_dir: str = "dataset", parser: str = "pymupdf4llm"):
        # 
        base_path = Path(__file__).resolve().parent.parent
        self.raw_dir = base_path / raw_dir
        self.output_dir = base_path / output_dir
        self.parser = parser
        
        # 
        if parser == "pymupdf4llm" and not PYMUPDF4LLM_AVAILABLE:
            print("  pymupdf4llm  pdfplumber")
            self.parser = "pdfplumber"
        if self.parser == "pdfplumber" and not PDFPLUMBER_AVAILABLE:
            print("  pdfplumber  markitdown")
            self.parser = "markitdown"
        if self.parser == "markitdown" and not MARKITDOWN_AVAILABLE:
            print("  PDF ")
            exit(1)
        
        #  markitdown
        self.md_converter = None
        if self.parser == "markitdown" and MARKITDOWN_AVAILABLE:
            self.md_converter = MarkItDown()
        
        #  ( .md )
        self.supported_extensions = ["*.pdf", "*.docx", "*.xlsx", "*.pptx", "*.md", "*.txt"]
    
    def _extract_pdf_with_pdfplumber(self, pdf_path: str) -> str:
        """ pdfplumber  PDF  - """
        text_content = ""
        with pdfplumber.open(pdf_path) as pdf:
            print(f"    PDF : {len(pdf.pages)}")
            for i, page in enumerate(pdf.pages):
                # 1: 
                text = page.extract_text()
                
                # 2:  layout 
                if not text or len(text.strip()) < 10:
                    text = page.extract_text(layout=True)
                
                # 3: 
                if not text or len(text.strip()) < 10:
                    chars = page.chars
                    if chars:
                        # 
                        sorted_chars = sorted(chars, key=lambda c: (c['top'], c['left']))
                        text = ''.join([c['text'] for c in sorted_chars])
                
                if text and len(text.strip()) > 0:
                    #  PDF 
                    text = self._clean_duplicate_chars(text)
                    text_content += text + "\n\n"
                    print(f"     {i+1} :  {len(text)} ")
                else:
                    print(f"      {i+1} : ")
                    # 
                    tables = page.extract_tables()
                    if tables:
                        print(f"        {len(tables)} ...")
                        for table in tables:
                            for row in table:
                                if row:
                                    text_content += " | ".join([str(cell) if cell else "" for cell in row]) + "\n"
                            text_content += "\n"
        print(f"    : {len(text_content)} ")
        return text_content
    
    def _clean_duplicate_chars(self, text: str) -> str:
        """ PDF ''"""
        if not text:
            return text
        
        result = []
        i = 0
        n = len(text)
        
        while i < n:
            # 
            if i + 1 < n and text[i] == text[i+1]:
                result.append(text[i])
                i += 2
            else:
                result.append(text[i])
                i += 1
        
        return ''.join(result)

    def setup_directories(self):
        """"""
        if not self.raw_dir.exists():
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            print(f" : {self.raw_dir}")
            print("  PDF/Word ")
            
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_all(self, force: bool = False):
        """"""
        self.setup_directories()
        
        #  raw 
        files_to_process = []
        for ext in self.supported_extensions:
            #  rglob 
            files_to_process.extend(self.raw_dir.rglob(ext))
            
        if not files_to_process:
            print(f"  {self.raw_dir} ")
            return

        print(f"  {len(files_to_process)} ...\n")
        if force:
            print("  \n")
        
        success_count = 0
        start_time = time.time()
        
        for file_path in files_to_process:
            #  raw_dir 
            rel_path = file_path.relative_to(self.raw_dir)
            
            # 
            output_dir_path = self.output_dir / rel_path.parent
            
            # 
            if not output_dir_path.exists():
                output_dir_path.mkdir(parents=True, exist_ok=True)
                
            base_name = file_path.stem
            output_path = output_dir_path / f"{base_name}.md"
            
            #  MD 
            if not force and output_path.exists() and os.path.getmtime(output_path) > os.path.getmtime(file_path):
                print(f"⏭ : {rel_path}")
                continue
                
            #  .md  .txt
            if file_path.suffix.lower() in ['.md', '.txt']:
                print(f" : {rel_path} -> {output_path.name}")
                try:
                    shutil.copy2(file_path, output_path)
                    print(f" : {output_path.name}")
                    success_count += 1
                except Exception as e:
                    print(f"  {rel_path}: {e}")
                continue

            print(f"⏳ : {rel_path} -> Markdown... ( {self.parser})")
            try:
                if file_path.suffix.lower() == '.pdf':
                    if self.parser == "pymupdf4llm" and PYMUPDF4LLM_AVAILABLE:
                        text_content = pymupdf4llm.to_markdown(str(file_path))
                    elif self.parser == "pdfplumber" and PDFPLUMBER_AVAILABLE:
                        text_content = self._extract_pdf_with_pdfplumber(str(file_path))
                    elif self.parser == "markitdown" and MARKITDOWN_AVAILABLE:
                        result = self.md_converter.convert(str(file_path))
                        text_content = result.text_content
                    else:
                        print(f"  ")
                        continue
                else:
                    #  PDF  markitdown
                    if MARKITDOWN_AVAILABLE:
                        result = self.md_converter.convert(str(file_path))
                        text_content = result.text_content
                    else:
                        print(f"   {file_path.suffix}  markitdown")
                        continue
                
                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(text_content)
                    
                print(f" : {output_path.name}")
                success_count += 1
            except Exception as e:
                print(f"  {rel_path}: {e}")

        cost_time = time.time() - start_time
        print(f"\n  {success_count}/{len(files_to_process)} : {cost_time:.2f}")
        print(f"  Markdown : {self.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=" Markdown ")
    parser.add_argument("--raw", type=str, default="data", help="")
    parser.add_argument("--out", type=str, default="dataset", help="Markdown ")
    parser.add_argument("--force", action="store_true", help="")
    parser.add_argument("--parser", type=str, default="pymupdf4llm", choices=["pymupdf4llm", "pdfplumber", "markitdown"], help="PDF  (: pymupdf4llm)")
    args = parser.parse_args()
    
    processor = DataPreprocessor(raw_dir=args.raw, output_dir=args.out, parser=args.parser)
    processor.process_all(force=args.force)