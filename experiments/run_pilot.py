"""Run from the repository root with Python 3.12 and requirements-pilot.txt."""
from categorical import fit_candidates
from compare_bc import compare
from pilot_bc import load_data, main

if __name__ == "__main__":
    main()
    data, train = load_data()
    fit_candidates(data, train)
    held = data[data.split != "train"].reset_index(drop=True)
    for name in ["pred_1.0", "categorical", "replica_43", "replica_44"]:
        compare(held, name)
