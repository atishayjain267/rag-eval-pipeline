import chromadb

client = chromadb.PersistentClient(path="chroma_db")


def collection_name(chunk_size, overlap, method="fixed"):
    if method == "fixed":
        return f"docs_{chunk_size}_{overlap}"
    return f"docs_{method}_{chunk_size}_{overlap}"


def index_chunks(chunks, chunk_size, overlap, method="fixed"):
    name = collection_name(chunk_size, overlap, method)
    try:
        client.delete_collection(name)
    except Exception:
        pass  # nothing to delete the first time

    collection = client.create_collection(name)
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"chunk_number": i} for i in range(len(chunks))],
    )
    return len(chunks)


def search_index(question, chunk_size, overlap, top_k=3, method="fixed"):
    collection = client.get_collection(collection_name(chunk_size, overlap, method))
    res = collection.query(query_texts=[question], n_results=top_k)
    return [
        {"chunk_number": meta["chunk_number"], "distance": round(dist, 3), "text": doc}
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]