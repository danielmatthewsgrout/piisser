# Tesseract language data

The API image installs Debian's `tesseract-ocr-eng` package, which provides
`/usr/share/tesseract-ocr/5/tessdata/eng.traineddata`. The image build verifies
that file is present.

Set `PIISSER_TESSDATA_DIR` to a directory containing `eng.traineddata` when
using a custom API runtime image.
