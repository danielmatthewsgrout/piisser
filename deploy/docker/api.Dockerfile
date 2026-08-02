FROM golang:1.26.5-alpine AS build
WORKDIR /src
COPY api/go.mod api/go.sum ./
RUN go mod download
COPY api/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/piisser ./cmd/piisser

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/piisser /piisser
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/piisser"]
