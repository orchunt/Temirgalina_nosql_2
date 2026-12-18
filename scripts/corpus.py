from sentence_transformers import SentenceTransformer, models

def encoder(name):
    backbone = models.Transformer(name, max_seq_length=512)
    pooling = models.Pooling(backbone.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[backbone, pooling])
