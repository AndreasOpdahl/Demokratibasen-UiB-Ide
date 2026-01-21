# This is a pure document-level raw corpus.

Each line is a JSON object with top-level fields:

* dokument_id: document UUID
* doc_type: type of document (e.g. meeting_minutes, meeting_agenda, case_attachment)
* kommune: municipality id (integer)
* tittel: document title
* url: source URL
* tekst: full document text (raw content)
