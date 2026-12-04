import sys


def main():
    a = sys.argv[1:]
    if a and a[0] == "batch":
        from .batch import cli
        return cli(a[1:])
    from .gui import main as gui_main
    gui_main(a)


if __name__ == "__main__":
    main()
