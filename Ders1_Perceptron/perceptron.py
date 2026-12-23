"""Tek nöronlu perceptron: önce tek örnek, sonra mantık kapıları."""
import random


class Perceptron:
    def __init__(self, giris_sayisi, ogrenme_orani=0.1, seed=6):
        rastgele = random.Random(seed)
        self.w = [rastgele.uniform(-1, 1) for _ in range(giris_sayisi)]
        self.b = rastgele.uniform(-1, 1)
        self.lr = ogrenme_orani

    def tahmin(self, x):
        z = sum(wi * xi for wi, xi in zip(self.w, x)) + self.b
        return 1 if z >= 0 else 0

    def egit(self, X, y, max_epoch=100):
        """Her örnekten sonra ağırlıkları günceller. Hatasız epoch'un
        numarasını, max_epoch içinde öğrenemezse None döndürür."""
        for epoch in range(1, max_epoch + 1):
            toplam_hata = 0
            for x, hedef in zip(X, y):
                hata = hedef - self.tahmin(x)
                if hata != 0:
                    toplam_hata += 1
                    self.w = [wi + self.lr * hata * xi for wi, xi in zip(self.w, x)]
                    self.b += self.lr * hata
            if toplam_hata == 0:
                return epoch
        return None


def tek_ornek():
    print("--- Tek örnek: x=(1, 0), hedef=1 ---")
    p = Perceptron(2)
    p.w, p.b = [-0.3, 0.5], 0.0
    print("Eğitimden önce tahmin:", p.tahmin([1, 0]))
    epoch = p.egit([[1, 0]], [1])
    print(f"Hata {epoch}. epoch'ta sıfırlandı, tahmin: {p.tahmin([1, 0])}\n")


def kapilar():
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    hedefler = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}
    for ad, y in hedefler.items():
        p = Perceptron(2)
        epoch = p.egit(X, y)
        print(f"--- {ad} ---")
        if epoch:
            print(f"{epoch} epoch'ta öğrenildi. w={[round(w, 3) for w in p.w]}, b={p.b:.3f}")
        else:
            print("100 epoch'ta öğrenilemedi (doğrusal olarak ayrılamıyor).")
        for x, hedef in zip(X, y):
            print(f"  {x} -> tahmin {p.tahmin(x)}, hedef {hedef}")


if __name__ == "__main__":
    tek_ornek()
    kapilar()
