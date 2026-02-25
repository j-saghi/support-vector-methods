# main.py

import argparse
import SVR
import SVC
import SVDD


def main():

    parser = argparse.ArgumentParser(
        description="Support Vector Methods Runner"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["svr", "svc", "svdd"],
        help="Select model to run"
    )

    parser.add_argument("--n_sample", type=int, default=50)
    parser.add_argument("--eps", type=float, default=0.3)
    parser.add_argument("--noise", type=float, default=6.0)
    parser.add_argument("--class_sep", type=float, default=0.2)

    args = parser.parse_args()

    if args.model == "svr":
        SVR.run_svr(
            n_sample=args.n_sample,
            eps=args.eps,
            noise=args.noise
        )

    elif args.model == "svc":
        SVC.run_svc(
            n_sample=args.n_sample,
            class_sep=args.class_sep
        )

    elif args.model == "svdd":
        SVDD.run_svdd(
            n_sample=args.n_sample
        )


if __name__ == "__main__":
    main()