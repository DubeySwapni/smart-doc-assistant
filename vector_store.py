from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

COLLECTION = "doc_chunks"
model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(path="qdrant_data")

def build_index(docs: list[Document])->None :
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(
            size=model.get_embedding_dimension(),
            distance=Distance.COSINE,
        ),
    )
    vectors=model.encode([d.page_content for d in docs])
    points=[
        PointStruct(id=i,vector=vec.tolist(), payload={"text":d.page_content , "page": d.metadata["page"]})
        for i,(vec,d) in enumerate(zip(vectors,docs))
    ]
    client.upsert(collection_name=COLLECTION,points=points)


def search(query: str, k:int)-> list[tuple[int,float]]:
    query_vec= model.encode(query).tolist()
    result= client.query_points(collection_name=COLLECTION, query=query_vec, limit=k)
    return [(point.id, point.score) for point in result.points]











