"""Explicit lexical retrieval features, independent of recording and input."""
import hashlib
import math


def lexical_vector(text,dimensions=768):
    text=''.join(text.lower().split());vector=[0.]*dimensions
    for n in (1,2,3):
        for i in range(max(0,len(text)-n+1)):
            digest=hashlib.blake2b(text[i:i+n].encode('utf-8'),digest_size=8).digest()
            vector[int.from_bytes(digest[:4],'little')%dimensions]+=1 if digest[4]&1 else -1
    norm=math.sqrt(sum(x*x for x in vector)) or 1
    return [x/norm for x in vector]
