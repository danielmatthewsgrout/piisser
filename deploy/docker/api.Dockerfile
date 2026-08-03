FROM golang:1.26.5-bookworm AS build
WORKDIR /src
COPY api/go.mod api/go.sum ./
RUN go mod download
COPY api/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/piisser ./cmd/piisser

FROM debian:bookworm-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*
RUN test -f /usr/share/tesseract-ocr/5/tessdata/eng.traineddata
COPY --from=build /out/piisser /piisser
ENV PIISSER_TESSERACT_BIN=/usr/bin/tesseract \
    PIISSER_TESSDATA_DIR=/usr/share/tesseract-ocr/5/tessdata
USER nobody
EXPOSE 8080
ENTRYPOINT ["/piisser"]
