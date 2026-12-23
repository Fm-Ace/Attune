"""Open the desktop app or run its background tracker"""

import sys

if __name__ == "__main__":
    # The packaged app uses the same executable for both processes
    if sys.argv[1:] == ["--tracker"]:
        import attune

        sys.exit(attune.main())

    from app.desktop import main

    main()
