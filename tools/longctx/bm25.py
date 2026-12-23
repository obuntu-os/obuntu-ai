"""Small in-memory BM25 over text chunks."""
import math
import re
from collections import Counter, defaultdict

STOP = set("a an the of for to is was were in on at by and or what who how which that it did does do with from many".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, chunks, k1=1.2, b=0.75):
        self.n, self.k1, self.b, self.post = len(chunks), k1, b, defaultdict(list)
        self.len = []
        for i, c in enumerate(chunks):
            w = words(c)
            self.len.append(len(w))
            for t, f in Counter(w).items():
                self.post[t].append((i, f))
        self.avg = sum(self.len) / max(1, self.n) or 1

    def top(self, query, k):
        s = defaultdict(float)
        for t in set(words(query)):
            p = self.post.get(t, ())
            idf = math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for i, f in p:
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(s, key=lambda i: (-s[i], i))[:k]


def fuse(*rankings, k=60):
    """Reciprocal rank fusion."""
    s = defaultdict(float)
    for r in rankings:
        for pos, i in enumerate(r):
            s[i] += 1 / (k + pos + 1)
    return sorted(s, key=lambda i: (-s[i], i))
