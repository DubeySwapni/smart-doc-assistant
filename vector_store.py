from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

COLLECTION = "doc_chunks"
model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(path="qdrant_data")

def build_index(chunks: list[str])->None :
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(
            size=model.get_embedding_dimension(),
            distance=Distance.COSINE,
        ),
    )
    vectors=model.encode(chunks)
    points=[
        PointStruct(id=i,vector=vec.tolist(), payload={"text":chunk})
        for i,(vec,chunk) in enumerate(zip(vectors,chunks))
    ]
    client.upsert(collection_name=COLLECTION,points=points)


def search(query: str, k:int)-> list[tuple[int,float]]:
    query_vec= model.encode(query).tolist()
    result= client.query_points(collection_name=COLLECTION, query=query_vec, limit=k)
    return [(point.id, point.score) for point in result.points]











