"""Freeze disjoint document and recall cohorts without evaluating checkpoints."""
import argparse
import collections
import hashlib
import itertools
import json
import random
import re

from datasets import Dataset
from transformers import AutoTokenizer

from review_provenance import ROOT, capture, seal, sha, write


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def articles(dataset):
    article = []
    for row in dataset:
        text = row["text"]
        heading = text.strip()
        if heading.startswith("= ") and heading.endswith(" =") and not heading.startswith("= =") and article:
            yield "".join(article)
            article = []
        article.append(text)
    if article:
        yield "".join(article)


def make_wiki(cfg, tokenizer, old):
    order = list(enumerate(articles(Dataset.from_file(str(ROOT / cfg["wiki_train_arrow"])))))
    random.Random(cfg["wiki_seed"]).shuffle(order)
    # Reject exact article and 257-token duplicates against all prior split manifests.
    used_documents = {row["document_sha256"] for row in old}
    used_prefixes = {row["token_sha256"] for row in old if "token_sha256" in row}
    selected = []
    count = cfg["discovery_documents"] + cfg["confirmation_documents"]
    for article_index, article in order:
        doc_hash = hashlib.sha256(" ".join(article.split()).encode()).hexdigest()
        if doc_hash in used_documents:
            continue
        tokens = tokenizer.encode(article, add_special_tokens=False)[:cfg["document_tokens"]]
        if len(tokens) != cfg["document_tokens"]:
            continue
        prefix_hash = token_hash(tokens[:257])
        if prefix_hash in used_prefixes:
            continue
        selected.append({
            "id": f"wiki-train/article-{article_index}", "family_id": f"wiki-train/article-{article_index}",
            "document_sha256": doc_hash, "input_sha256": token_hash(tokens), "tokens": tokens, "task": "wiki",
        })
        used_documents.add(doc_hash)
        used_prefixes.add(prefix_hash)
        if len(selected) == count:
            break
    assert len(selected) == count
    return selected


def make_recall(cfg, tokenizer, old):
    rng = random.Random(cfg["recall_seed"])
    old_keys = {key for row in old for key in row["key_strings"]}
    names = [key.split(" ", 1)[0] for key in sorted(old_keys)]
    surnames = [key.split(" ", 1)[1].split("'s ", 1)[0] for key in sorted(old_keys)]
    objects = [key.split("'s ", 1)[1] for key in sorted(old_keys)]
    possible = itertools.product(sorted(set(names)), sorted(set(surnames)), sorted(set(objects)))
    bank = [f"{name} {surname}'s {item}" for name, surname, item in possible]
    bank = [key for key in bank if key not in old_keys]
    rng.shuffle(bank)
    colors = ["red", "blue", "green", "yellow"]
    labels = [tokenizer.encode(" " + color, add_special_tokens=False) for color in colors]
    assert all(len(label) == 1 for label in labels)
    labels = [label[0] for label in labels]
    total_context = cfg["recall_prefix"] + cfg["recall_gap"]
    terminal = cfg["recall_terminal_context"]
    phrases = [
        " The office opened early and a visitor read the timetable.",
        " Several people waited near the station for the morning train.",
        " A worker described the room and noted the opening hours.",
        " The building had wide windows and a desk near the entrance.",
    ]
    filler = [tokenizer.encode(phrase, add_special_tokens=False) for phrase in phrases]
    def pad(length):
        result = []
        while len(result) < length:
            result.extend(rng.choice(filler))
        return result[:length]

    count = cfg["discovery_families"] + cfg["confirmation_families"]
    result = []
    for i in range(count):
        keys = bank[5*i:5*i+5]
        target, partner = (i // 4) % 4, ((i // 4) + 1) % 4
        assignment = [None] * 4
        assignment[target], assignment[partner] = i % 4, (i + 1) % 4
        spare = [j for j in range(4) if j not in assignment]
        rng.shuffle(spare)
        assignment = [spare.pop() if j is None else j for j in assignment]
        def facts(values):
            return [
                tokenizer.encode(f"\nThe access color for {key} is {colors[value]}.", add_special_tokens=False)
                for key, value in zip(keys, values)
            ]
        def query(key):
            return tokenizer.encode(f"\n\nThe access color for {key} is", add_special_tokens=False)

        remaining = terminal - sum(map(len, facts(assignment)))
        assert remaining > 0
        cuts = sorted([0, remaining, *(rng.randrange(remaining + 1) for _ in range(4))])
        pieces = [pad(right - left) for left, right in zip(cuts, cuts[1:])]
        preamble = pad(total_context - terminal)
        for v in (0, 1):
            values = assignment.copy()
            if v:
                values[target], values[partner] = values[partner], values[target]
            # Replay the same filler and fact positions for both variants.
            context = list(preamble)
            fact_offsets = []
            for piece, fact in zip(pieces, facts(values)):
                context.extend(piece)
                fact_offsets.append(len(context))
                context.extend(fact)
            context.extend(pieces[-1])
            assert len(context) == total_context
            prompt = context + query(keys[target])
            null_prompt = context + query(keys[-1])
            decoded_context, decoded_query = tokenizer.decode(prompt).rsplit("\n\n", 1)
            decoded_facts = dict(re.findall(r"The access color for ([^\n]+?) is (red|blue|green|yellow)[.]", decoded_context))
            query_key = re.fullmatch(r"The access color for (.+) is", decoded_query).group(1)
            assert decoded_facts[query_key] == colors[values[target]] and len(decoded_facts) == 4
            assert keys[-1] not in decoded_facts
            result.append({
                "id": f"phase3a/recall/{i:04d}/v{v}", "family_id": f"phase3a/recall/{i:04d}", "variant": v,
                "tokens": prompt, "null_tokens": null_prompt, "input_sha256": token_hash(prompt),
                "null_sha256": token_hash(null_prompt), "target_token": labels[values[target]], "label_ids": labels,
                "key_strings": keys, "target_fact_offset": fact_offsets[target], "task": "recall",
            })
        assert sum(a != b for a, b in zip(result[-1]["tokens"], result[-2]["tokens"], strict=True)) == 2
    assert not old_keys.intersection(key for row in result for key in row["key_strings"])
    for split in (result[:2*cfg["discovery_families"]], result[2*cfg["discovery_families"]:]):
        assert len(set(collections.Counter(row["target_token"] for row in split).values())) == 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3a-data.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    wiki_paths = [f"assets/data/{name}.jsonl" for name in ("calibration", "validation", "test", "smoke_wikitext")]
    recall_paths = [f"assets/recall_review_v1/{name}.jsonl" for name in ("calibration", "validation", "test")]
    write(out / "provenance.json", capture(
        {**cfg, **vars(args)}, [args.config, cfg["wiki_train_arrow"], "configs/data_revisions.json", *wiki_paths, *recall_paths],
        models=["gpt-neox-20b"], cuda=False,
    ))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "assets/models/gpt-neox-20b", local_files_only=True)
    wiki = make_wiki(cfg, tokenizer, [row for path in wiki_paths for row in rows(ROOT/path)])
    recall = make_recall(cfg, tokenizer, [row for path in recall_paths for row in rows(ROOT/path)])
    sets = {}
    for label, dataset, split in (("wiki", wiki, cfg["discovery_documents"]), ("recall", recall, 2*cfg["discovery_families"])):
        sets[f"{label}-discovery"] = dataset[:split]
        sets[f"{label}-confirmation"] = dataset[split:]
    assert len({r["input_sha256"] for r in wiki + recall}) == len(wiki) + len(recall)
    for name, examples in sets.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in examples))
    write(out / "summary.json", {
        "status": "PASS", "seed": [cfg["wiki_seed"], cfg["recall_seed"]],
        "manifest": {
            name: {"sha256": sha(out / f"{name}.jsonl"), "rows": len(examples), "units": len({r["family_id"] for r in examples})}
            for name, examples in sets.items()
        },
        "phase2_overlap": {"wiki_document_and_257_prefix": 0, "recall_entity_key": 0},
        "limitation": "Exact article/prefix and entity isolation. Pretraining contamination and near-duplicate text are not ruled out.",
    })
    seal(out)


if __name__ == "__main__":
    main()
