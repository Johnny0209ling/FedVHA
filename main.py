"""Command-line entry point for FedVHA experiments."""

from args import args_parser
from server import FedVHA


def main():
    """Build and run a FedVHA simulation from command-line arguments."""
    args = args_parser()
    trainer = FedVHA(args)
    trainer.server()


if __name__ == "__main__":
    main()
