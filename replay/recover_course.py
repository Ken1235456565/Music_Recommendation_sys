"""Extract selected original functions without executing notebook setup or I/O.

The course notebook is an external private input. This tool contains no team code.
Generated kernels remain in the caller's local evidence directory.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
from replay.common import file_hash, save_json

CELL_FUNCTIONS = {
    21: {"safe_str", "clean_basic_text", "list_to_text", "normalize_category", "word_count", "truncate_by_words", "normalize_spaces", "score_review_text", "normalize_for_dup", "make_dup_key", "should_keep_duplicate_by_rating", "build_final_text", "split_text_into_word_chunks"},
    23: {"is_probably_english_fast", "process_review_batch_2023_fast", "merge_batch_results_into_heaps"},
}
CONSTANTS = {"CONFIG_2023", "LOW_VALUE_WORDS", "MUSIC_WORDS", "COMMON_ENGLISH_WORDS", "CELL2_MIN_CHAR_LEN", "CELL2_MIN_WORD_LEN"}

def recover(notebook, output):
    nb = json.loads(Path(notebook).read_text())
    fragments, locators, found = [], [], set()
    for index, names in CELL_FUNCTIONS.items():
        raw = "".join(nb["cells"][index]["source"])
        # Only neutralize shell/magic lines so AST inspection can reach the definitions.
        # None of the imports, install cells, or top-level notebook statements are run.
        code = "\n".join(" "*(len(x)-len(x.lstrip()))+"pass" if x.lstrip().startswith(("!", "%")) else x for x in raw.splitlines())
        for node in ast.parse(code).body:
            name = node.name if isinstance(node, ast.FunctionDef) else None
            if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name not in CONSTANTS: continue
                ast.literal_eval(node.value)  # external constants must be literal data
            elif name not in names:
                continue
            segment = ast.get_source_segment(code, node)
            fragments.append(segment)
            found.add(name)
            locators.append({"name":name,"cell_zero_based":index,"line_in_cell":node.lineno,
                             "source_sha256":hashlib.sha256(segment.encode()).hexdigest()})
    expected = set.union(*CELL_FUNCTIONS.values(), CONSTANTS)
    if found != expected: raise ValueError(f"Missing or unexpected extraction names: {found ^ expected}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    module = output/"course_kernels.py"
    if module.exists(): raise FileExistsError(module)
    module.write_text("# Private recovery from original course notebook; do not publish.\nimport re, html, heapq\nimport pandas as pd\n\n"+"\n\n".join(fragments)+"\n")
    receipt = {"original_notebook":str(Path(notebook).resolve()),"notebook_sha256":file_hash(notebook),
               "kernels_sha256":file_hash(module),"fragments":locators,
               "execution_policy":"Only selected function definitions and literal constants; no notebook side effects.",
               "modifications_to_extracted_functions":[],"publication":"Private local recovery; no individual ownership inferred."}
    save_json(output/"recovery_manifest.json", receipt)
    return receipt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--notebook",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    receipt = recover(a.notebook,a.output)
    print(json.dumps({"fragments":len(receipt["fragments"]),"kernels_sha256":receipt["kernels_sha256"]}))

if __name__=="__main__": main()
