"""Shared model setup for the live voice loop and KWS demo."""

def create_spotter(sherpa_onnx, args):

    model_dir = args.model_dir.resolve()
    keywords_file = args.keywords.resolve()

    model_files = {
        "tokens": model_dir / "tokens.txt",
        "encoder": model_dir /
        "encoder-epoch-13-avg-2-chunk-16-left-64.onnx",
        "decoder": model_dir /
        "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
        "joiner": model_dir /
        "joiner-epoch-13-avg-2-chunk-16-left-64.onnx",
    }

    for path in [
        *model_files.values(),
        keywords_file,
    ]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

    return sherpa_onnx.KeywordSpotter(
        **{
            name: str(path)
            for name, path in model_files.items()
        },
        keywords_file=str(keywords_file),
        num_threads=2,
        max_active_paths=4,
        keywords_score=args.score,
        keywords_threshold=args.threshold,
        num_trailing_blanks=args.trailing_blanks,
        provider="cpu",
    )
