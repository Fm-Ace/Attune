"""Download only the files Attune needs for offline predictions."""

from ml.classifier import MODEL, REVISION, load_classifier, model_folder

if __name__ == "__main__":
    model_folder(MODEL, REVISION, download=True)
    load_classifier()("Chrome", "Python documentation", "Read documentation")
    print(f"{MODEL} is ready.")
