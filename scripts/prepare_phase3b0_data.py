"""Create new cohorts solely from unused documents and unused recall entities."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from prepare_phase3a_data import make_recall, make_wiki, rows, token_hash
from review_provenance import ROOT, capture, seal, sha, write


def read_manifest(path):
    return json.loads(path.read_text())["manifest"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--recall-from")
    a = parser.parse_args()
    cfg = json.loads((ROOT/a.config).read_text())
    out = ROOT/a.output
    out.mkdir(parents=True, exist_ok=False)
    old_wiki = [f"assets/data/{x}.jsonl" for x in ("calibration", "validation", "test", "smoke_wikitext")]
    old_recall = [f"assets/recall_review_v1/{x}.jsonl" for x in ("calibration", "validation", "test")]
    for split in ("discovery", "confirmation"):
        old_wiki.append(f"results/phase3a/data-v1/wiki-{split}.jsonl")
        old_recall.append(f"results/phase3a/data-v1/recall-{split}.jsonl")
    reuse = [f"{a.recall_from}/recall-{split}.jsonl" for split in ("discovery","confirmation")] if a.recall_from else []
    if reuse:
        original=read_manifest(ROOT/a.recall_from/"summary.json")
        for relative in reuse:
            assert sha(ROOT/relative)==original[Path(relative).stem]["sha256"]
    write(out/"provenance.json", capture({**cfg, **vars(a)}, [a.config, cfg["wiki_train_arrow"],
          "configs/data_revisions.json", *old_wiki, *old_recall, *reuse], models=["gpt-neox-20b"], cuda=False))
    tokenizer = AutoTokenizer.from_pretrained(ROOT/"assets/models/gpt-neox-20b", local_files_only=True)
    prior_wiki = [r for file in old_wiki for r in rows(ROOT/file)]
    for r in prior_wiki:
        r["token_sha256"] = token_hash(r["tokens"][:257])
    prior_recall = [r for file in old_recall for r in rows(ROOT/file)]
    wiki = make_wiki(cfg, tokenizer, prior_wiki)
    recall = [r for file in reuse for r in rows(ROOT/file)] if reuse else make_recall(cfg, tokenizer, prior_recall)
    for r in recall:
        for key in ("id","family_id"):
            r[key] = r[key].replace("phase3a/", "phase3b0/")
    manifest = {}
    for task, data, count in (("wiki",wiki,cfg["discovery_documents"]),
                              ("recall",recall,2*cfg["discovery_families"])):
        for split, cohort in (("discovery", data[:count]), ("confirmation", data[count:])):
            name = f"{task}-{split}"
            path = out/(name+".jsonl")
            path.write_text("".join(json.dumps(r)+"\n" for r in cohort))
            if reuse and task=="recall":
                assert path.read_bytes()==(ROOT/a.recall_from/path.name).read_bytes()
            manifest[name] = {"sha256":sha(path),"rows":len(cohort),"units":len({r["family_id"] for r in cohort})}
    assert len({r["input_sha256"] for r in wiki+recall}) == len(wiki)+len(recall)
    assert not {r["document_sha256"] for r in wiki} & {r["document_sha256"] for r in prior_wiki}
    assert not {v for r in recall for v in r["key_strings"]} & {v for r in prior_recall for v in r["key_strings"]}
    write(out/"summary.json", {"status":"PASS","manifest":manifest,"exact_document_overlap":0,
          "exact_recall_entity_overlap":0,"old_document_rows":len(prior_wiki),"old_recall_rows":len(prior_recall),
          "limitation":"Pretraining and near-duplicate contamination not checked."})
    seal(out)


if __name__ == "__main__":
    main()
