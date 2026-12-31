"""Evaluate Hermes-authored fictional conversations using the standard harness benchmark.

Use: python3 -m case_studies.hermes_eval --model MODEL --profile PROFILE --output PATH
"""
from . import expansive_eval, hermes_corpus


def main():
    expansive_eval.generate = hermes_corpus.generate
    expansive_eval.main()


if __name__ == '__main__':
    main()
