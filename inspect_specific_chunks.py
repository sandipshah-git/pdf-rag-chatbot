import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

chunk_ids = [
    "page_34_recursive_3",
    "page_35_recursive_1"
]

results = collection.get(
    ids=chunk_ids,
    include=["documents", "metadatas"]
)

for chunk_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    print("\n" + "=" * 60)
    print("CHUNK ID:", chunk_id)
    print("METADATA:", metadata)
    print("TEXT:\n", document)