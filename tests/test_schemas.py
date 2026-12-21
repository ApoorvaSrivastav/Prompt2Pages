import hashlib
from prompt2pages.schemas import DocumentRecord, stable_document_id

def test_mapping_and_preservation():
    raw={"id":"abc","text":"hello","language":"en","token_count":1,"extra":{"x":2}}
    doc=DocumentRecord.from_fineweb(raw,source="fw",dataset_config="sample")
    assert doc.text_hash==hashlib.sha256(b"hello").hexdigest()
    assert doc.source_document_id=="abc" and doc.metadata=={"extra":{"x":2}}
    assert doc.document_id==DocumentRecord.from_fineweb(raw,source="fw",dataset_config="sample").document_id
    assert stable_document_id("fw","sample",None,"hello")==stable_document_id("fw","sample",None,"hello")

def test_missing_optional_fields():
    doc=DocumentRecord.from_fineweb({"text":"x"},source="fw",dataset_config="sample")
    assert doc.url is None and doc.source_document_id is None
