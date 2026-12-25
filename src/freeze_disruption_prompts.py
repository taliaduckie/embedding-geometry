"""Materialize fixed document-blocked GPT-2 disruption prompts from Gutenberg books."""
import argparse
import hashlib
import json
import re
from pathlib import Path

FOILS = [
    ("Austen", 1342, 161), ("Dickens", 1400, 98), ("Twain", 74, 76),
    ("Stevenson", 43, 120), ("Alcott", 514, 2788), ("Wells", 35, 36),
    ("Doyle", 1661, 2097), ("Burnett", 113, 146),
]
TASK = [
    "After recording the solo, the producer thought the tone was",
    "Based on the trial batch, the baker said the texture was",
    "In the independent audit, the documentation was judged to be",
    "After reading the report twice, I think the explanation is",
    "The review panel agreed that the proposal was",
    "Given the acoustics of the room, the balance of the quartet was",
    "The mechanic examined the replacement and said the fit was",
    "On the first pass through the sample, its clarity was",
    "The coach reviewed the footage and said the timing was",
    "For use on rough roads, the suspension seems",
    "The buyer thought the finish on the repaired cabinet was",
    "With the speakers at their usual level, the sound is",
    "In the second rehearsal the ensemble's coordination was",
    "To someone learning the basics, the instructions are",
    "The editor's assessment was that the pacing of the chapter was",
    "Judging by the practice run, the route signage is",
    "After inspecting the print, the photographer said the contrast was",
    "Once the oven reaches temperature, its heat distribution is",
    "The technician compared the readings and said the repeatability was",
    "After the final round, the judges thought the player's control was",
]


def extract(text):
    start = re.search(r"^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*$", text, re.M | re.I)
    end = re.search(r"^\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*$", text, re.M | re.I)
    if not start or not end or start.end() >= end.start():
        raise ValueError("missing Gutenberg text boundaries")
    body = " ".join(text[start.end():end.start()].split())
    words = body.split()
    if len(words) < 1000:
        raise ValueError("unexpectedly short book")
    return [" ".join(words[len(words)*j//10:len(words)*j//10+24]) for j in range(1, 9)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("books", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"calibration": [], "verification": [], "fresh_task": TASK}
    for author, left, right in FOILS:
        for split, pg in (("calibration", left), ("verification", right)):
            raw = (args.books / f"{pg}.txt").read_bytes()
            text = raw.decode("utf-8-sig").replace("\r\n", "\n")
            title = re.search(r"^Title: (.+)$", text, re.M)
            result[split].append({"author_block": author, "gutenberg_id": pg,
                                  "title": title.group(1) if title else None,
                                  "url": f"https://www.gutenberg.org/cache/epub/{pg}/pg{pg}.txt",
                                  "source_sha256": hashlib.sha256(raw).hexdigest(),
                                  "prompts": extract(text)})
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
