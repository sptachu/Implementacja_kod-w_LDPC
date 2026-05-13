"""
Krok 3: Dekoder LDPC wykorzystujący algorytm Min-Sum.
Plik: ldpc_decoder.py
"""

import numpy as np


def min_sum_decode(llr, H, max_iter=50):
    """
    Dekoduje słowo kodowe za pomocą algorytmu Min-Sum.
    Wykorzystuje pełną wektoryzację (brak pętli po węzłach) dla maksymalnej wydajności.

    Parametry:
    llr (numpy.ndarray): Wektor wejściowych wartości Log-Likelihood Ratio (1 x n).
    H (numpy.ndarray): Macierz kontroli parzystości (m x n).
    max_iter (int): Maksymalna liczba iteracji dekodera.

    Zwraca:
    tuple: (odkodowane_slowo_kodowe, liczba_wykonanych_iteracji, czy_sukces)
    """
    m, n = H.shape

    # Inicjalizacja macierzy wiadomości
    # M_cv: wiadomości od Check Nodes do Variable Nodes
    # M_vc: wiadomości od Variable Nodes do Check Nodes
    M_cv = np.zeros((m, n))

    # Inicjalizacja wiadomości od zmiennych do kontrolnych jako wartości LLR
    # Mnożymy przez H, aby zachować tylko wiadomości na istniejących krawędziach grafu
    M_vc = H * llr

    for iteration in range(max_iter):

        # ==========================================
        # 1. KROK POZIOMY (Check Node Update)
        # ==========================================
        # Dla każdego węzła kontrolnego c i połączonego z nim węzła zmiennego v:
        # Przekazujemy znak będący iloczynem znaków pozostałych węzłów
        # oraz amplitudę będącą minimum z amplitud pozostałych węzłów.

        # --- ZNAKI ---
        # Bierzemy znaki wiadomości. Ustawiamy 1 dla wartości 0, żeby nie wyzerować iloczynów
        S = np.sign(M_vc)
        S = np.where(S == 0, 1, S)

        # Ukrywamy znaki tam, gdzie nie ma krawędzi (H==0 ustawiamy na 1, neutralne dla mnożenia)
        S_masked = np.where(H == 1, S, 1)

        # Iloczyn znaków w całym wierszu
        row_prod = np.prod(S_masked, axis=1, keepdims=True)

        # Aby uzyskać iloczyn Z WYKLUCZENIEM danego węzła, mnożymy przez znak tego węzła
        # Ponieważ znak to 1 lub -1, zachodzi X * X = 1 (czyli operacja jest odwracalna)
        S_ext = row_prod * S_masked

        # --- AMPLITUDY ---
        AbsA = np.abs(M_vc)

        # Tam gdzie nie ma krawędzi, ustawiamy nieskończoność, żeby nie zaburzać minimum
        AbsA_masked = np.where(H == 1, AbsA, np.inf)

        # Szukamy pierwszego i drugiego minimum w każdym wierszu
        # Używamy argsort do łatwego znalezienia dwóch najmniejszych elementów
        sorted_idx = np.argsort(AbsA_masked, axis=1)
        idx1 = sorted_idx[:, 0]  # Indeksy najmniejszych elementów
        idx2 = sorted_idx[:, 1]  # Indeksy drugich najmniejszych elementów

        min1 = np.take_along_axis(AbsA_masked, idx1[:, None], axis=1)
        min2 = np.take_along_axis(AbsA_masked, idx2[:, None], axis=1)

        # Domyślnie wszystkie węzły w wierszu otrzymają wartość pierwszego minimum
        Mag_ext = np.repeat(min1, n, axis=1)

        # JEDNAKŻE, węzeł który sam podał najmniejszą wartość,
        # musi otrzymać DRUGIE minimum (wykluczenie samego siebie)
        Mag_ext[np.arange(m), idx1] = min2.flatten()

        # Aktualizacja wiadomości od węzłów kontrolnych (Znak * Amplituda * Maska grafu)
        M_cv = S_ext * Mag_ext * H

        # ==========================================
        # 2. KROK PIONOWY (Variable Node Update)
        # ==========================================
        # Węzeł zmienny sumuje informacje z kanału (LLR) oraz ze wszystkich
        # innych węzłów kontrolnych, z którymi jest połączony.

        # Sumujemy WSZYSTKIE wiadomości z kolumny + informacja pierwotna (LLR)
        total_L = llr + np.sum(M_cv, axis=0)

        # Aby wysłać wiadomość z powrotem, od całkowitej sumy odejmujemy
        # wiadomość od węzła docelowego (wykluczenie samego siebie)
        M_vc = total_L[None, :] - M_cv
        M_vc = M_vc * H  # Ograniczenie tylko do istniejących krawędzi

        # ==========================================
        # 3. TWARDA DECYZJA I EARLY STOPPING
        # ==========================================
        # Na podstawie łącznej sumy wiedzy (total_L) podejmujemy decyzję:
        # LLR > 0 oznacza bit 0, LLR < 0 oznacza bit 1.
        c_hat = (total_L < 0).astype(int)

        # Weryfikacja syndromu: H * c^T = 0 (mod 2)
        syndrome = np.dot(H, c_hat) % 2

        if np.all(syndrome == 0):
            # Jeśli syndrom jest czysty, przerywamy iteracje (Early Stopping)
            return c_hat, iteration + 1, True

    # Jeśli pętla dobiegnie końca bez wyzerowania syndromu:
    return c_hat, max_iter, False


# Blok testowy
if __name__ == "__main__":
    print("--- Testowanie Modułu Dekodera Min-Sum ---")

    # Tworzymy trywialną macierz H i wektor (kod powtórzeniowy 1x3 na potrzeby szybkiego testu)
    # Równanie H: c1 + c2 = 0 oraz c2 + c3 = 0 (wymusza c1=c2=c3)
    H_test = np.array([
        [1, 1, 0],
        [0, 1, 1]
    ])

    # Załóżmy, że nadano słowo [0, 0, 0]. Zmodulowano na [1, 1, 1].
    # Kanał mocno zaszumił drugi bit, odwracając go (LLR ujemne dla 1):
    # LLR: + oznacza tendencję do '0', - oznacza tendencję do '1'
    llr_test = np.array([2.5, -1.5, 3.0])

    print("Macierz H:")
    print(H_test)
    print(f"\nOtrzymane wartości LLR: {llr_test}")
    print("Ze względu na błędny drugi bit (ujemne LLR), twarda decyzja z samego kanału dałaby: [0, 1, 0]")

    decoded_bits, iters, success = min_sum_decode(llr_test, H_test, max_iter=10)

    print("\nWyniki dekodowania:")
    print(f"Odkodowane bity : {decoded_bits}")
    print(f"Liczba iteracji : {iters}")
    print(f"Sukces (Syndrom=0): {success}")

    if np.array_equal(decoded_bits, [0, 0, 0]):
        print("\nSUKCES: Algorytm Min-Sum skutecznie wykorzystał sąsiednie bity do poprawy błędnego środkowego bitu!")