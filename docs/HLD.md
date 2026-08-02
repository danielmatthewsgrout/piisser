# High Level Design

## Objective

Provide an API for applications to send data to be checked for sensitive and personal information.  The API will respond with the locations of the sensistive data, not the data itself.

The system must be secure.  No input can be saved on file system or cache.  Data must only exist in memory as long as needed to perform operations.

## Technology

Deployment: Docker, K8s, Openshift
API Service: Golang
Model: Tensorflow
Training: Python

## Safety

* Rate limits
* Size limit on input per endpoint type - e.g. text
* Approach is minimal lifespan of data - it must be purged as soon as it is no longer needed.  No persistence.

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

### Sagger Docs

/api/v1/docs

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
