"""Exercise the configured full pipeline against the reference Transformer paper."""
from src.config import Settings
from src.service import Library


def main():
    library = Library("full", Settings())
    try:
        if not library.status()["ready"]:
            raise SystemExit("Build the reference index first. See README.md.")
        response = library.query("What optimizer was used to train the Transformer?")
        print(response.answer)
        for c in response.citations:
            print(c.marker, c.snippet)
        import re
        if not any("attention is all you need" in c.paper_title.lower()
                   and re.search(r"\badam\b", c.snippet, re.I) and c.page_number == 7
                   and re.search(r"\badam\b", claim.text, re.I)
                   for claim in response.claims for c in claim.citations):
            raise SystemExit("Expected Adam with supporting text on PDF page 7. Inspect scripts.search.")
        print("PASS: answer and citation contain Adam on page 7.")
    finally:
        library.close()


if __name__ == "__main__":
    main()
