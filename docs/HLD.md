# High Level Design

## Detection

Two Phase:

1) Regular Expressions, configured in JSON file in codebase
2) Model based - detects named entities that are Pro Nouns, addresses, and other PII

## Regular Expression Configuration

```json
[
    {"name":"name of pattern", "pattern","regular expression"}
]
```

## API

## Request

/api/v1/find/ascii

Assumes innput is plain ASCII - i.e. text file.

POST with multipart body.  The body is the text to search for PII

### API Response Format

```json
{
    "innput_hash":"a1dd1d1dsdsad23",
    "bytes_processed":1024,
    "elapsed_time":1002,
    "detected_entity":[
        {"type":"pii", "sub_type":"address","start":20,"end":40,"entity_hash":"9u09uj9jilksnadkla"}
    ]
}
```
