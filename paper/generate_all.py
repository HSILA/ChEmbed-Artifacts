#!/usr/bin/env python3

from generate_figure2 import main as generate_figure
from generate_table3 import generate_table as generate_table3
from generate_table4 import generate_table as generate_table4
from generate_table5 import main as generate_table5
from generate_table6 import main as generate_table6


def main() -> None:
    generate_table3()
    generate_table4()
    generate_table5()
    generate_table6()
    generate_figure()


if __name__ == "__main__":
    main()
