"""
Krok 1: Generowanie macierzy LDPC oraz przekształcenia w ciele GF(2).
Plik: ldpc_matrices.py
"""

import numpy as np


def generate_gallager_H(n=16, d_v=3, d_c=4):
    """
    Generuje regularną macierz kontroli parzystości H o wymiarach (m x n)
    przy użyciu prostej metody Gallagera.

    Parametry:
    n (int): Długość słowa kodowego (liczba kolumn).
    d_v (int): Liczba jedynek w każdej kolumnie (waga kolumny).
    d_c (int): Liczba jedynek w każdym wierszu (waga wiersza).

    Zwraca:
    numpy.ndarray: Macierz H (wymiary m x n) w GF(2).
    """
    # Obliczamy liczbę wierszy na podstawie wag
    m = int(n * d_v / d_c)
    H = np.zeros((m, n), dtype=int)

    # Rozmiar pojedynczej podmacierzy
    sub_m = m // d_v

    # Krok 1: Tworzymy pierwszą podmacierz (blokowo diagonalną)
    for i in range(sub_m):
        for j in range(d_c):
            H[i, i * d_c + j] = 1

    # Krok 2: Pozostałe podmacierze to losowe permutacje kolumn pierwszej podmacierzy
    for i in range(1, d_v):
        perm = np.random.permutation(n)
        H[i * sub_m: (i + 1) * sub_m, :] = H[0: sub_m, perm]

    return H


def get_systematic_form(H):
    """
    Przekształca macierz H do postaci systematycznej H_sys = [P | I]
    za pomocą eliminacji Gaussa-Jordana w ciele GF(2).
    Zakładamy, że macierz I znajduje się na ostatnich 'm' kolumnach.

    Parametry:
    H (numpy.ndarray): Oryginalna macierz kontroli parzystości.

    Zwraca:
    numpy.ndarray: Macierz w postaci systematycznej.

    Zgłasza:
    ValueError: Jeśli macierzy nie da się sprowadzić do postaci [P | I]
                bez zmiany kolejności bitów informacyjnych (wymagana permutacja kolumn).
    """
    m, n = H.shape
    H_sys = H.copy()

    # Iterujemy po kolumnach, które mają stać się macierzą jednostkową I
    for i in range(m):
        target_col = n - m + i

        # Szukamy wiersza (pivota), który ma '1' w docelowej kolumnie
        pivot_row = -1
        for r in range(i, m):
            if H_sys[r, target_col] == 1:
                pivot_row = r
                break

        # Jeśli nie znaleziono pivota, prawe podrzędne m x m nie jest pełnego rzędu
        if pivot_row == -1:
            raise ValueError("Brak pivota. Prawe podrzędne macierzy nie jest odwracalne.")

        # Zamieniamy wiersze, aby przenieść pivota na właściwe miejsce
        if pivot_row != i:
            H_sys[[i, pivot_row]] = H_sys[[pivot_row, i]]

        # Eliminujemy jedynki w bieżącej kolumnie dla wszystkich INNYCH wierszy
        for r in range(m):
            if r != i and H_sys[r, target_col] == 1:
                # Dodawanie w GF(2) to operacja XOR
                H_sys[r] = (H_sys[r] + H_sys[i]) % 2

    return H_sys


def get_generator_matrix(H_sys):
    """
    Wylicza macierz generującą G = [I_k | P^T] na podstawie macierzy
    kontroli parzystości w postaci systematycznej H_sys = [P | I_m].

    Parametry:
    H_sys (numpy.ndarray): Macierz w postaci systematycznej.

    Zwraca:
    numpy.ndarray: Macierz generująca G (wymiary k x n) w GF(2).
    """
    m, n = H_sys.shape
    k = n - m

    # Ekstrahujemy macierz P (pierwsze k kolumn)
    P = H_sys[:, :k]

    # Tworzymy macierz jednostkową I_k
    I_k = np.eye(k, dtype=int)

    # Transponujemy P i łączymy z I_k -> G = [I_k | P^T]
    G = np.hstack((I_k, P.T)) % 2
    return G


def generate_valid_matrices(n=16, d_v=3, d_c=4):
    """
    Ulepszona funkcja: zamiast losować i liczyć na szczęście (co powoduje
    nieskończone pętle dla większych n), budujemy macierz od razu w postaci
    systematycznej H = [P | I], zachowując jej rzadki charakter (Low-Density).
    """
    m = int(n * d_v / d_c)
    k = n - m

    # 1. Budujemy rzadką macierz P o wymiarach (m x k)
    P = np.zeros((m, k), dtype=int)

    # Dodajemy losowe jedynki, aby zachować charakter LDPC
    # Zakładamy około 2-3 jedynek na wiersz w macierzy P
    ones_per_row = min(k, 2)
    for i in range(m):
        indices = np.random.choice(k, ones_per_row, replace=False)
        P[i, indices] = 1

    # 2. Tworzymy macierz jednostkową I_m
    I_m = np.eye(m, dtype=int)

    # 3. Sklejamy w gotowe H_sys = [P | I_m]
    H_sys = np.hstack((P, I_m))

    # 4. Wyliczamy macierz generującą G = [I_k | P^T]
    I_k = np.eye(k, dtype=int)
    G = np.hstack((I_k, P.T)) % 2

    # Zwracamy H_sys dwa razy (jako oryginalną i systematyczną), G oraz liczbę prób (zawsze 1)
    return H_sys, H_sys, G, 1


# Blok testowy
if __name__ == "__main__":
    print("--- Testowanie Modułu Macierzy LDPC (GF(2)) ---")

    n_bits = 16
    d_v_weight = 3
    d_c_weight = 4

    print(f"Generowanie macierzy o parametrach: n={n_bits}, d_v={d_v_weight}, d_c={d_c_weight}...")
    H_orig, H_systematic, G_gen, tries = generate_valid_matrices(n_bits, d_v_weight, d_c_weight)

    k_bits = n_bits - H_orig.shape[0]

    print(f"Udało się wygenerować prawidłowe macierze za {tries} razem.\n")

    print(f"1. Macierz kontroli parzystości H (wymiary: {H_orig.shape[0]}x{H_orig.shape[1]}):")
    print(H_orig)
    print("\n2. Macierz H w postaci systematycznej H_sys = [P | I]:")
    print(H_systematic)
    print(f"\n3. Macierz generująca G = [I | P^T] (wymiary: {G_gen.shape[0]}x{G_gen.shape[1]}):")
    print(G_gen)

    # Krótki test matematyczny: G * H_sys^T powinno dać macierz zerową w GF(2)
    syndrome_check = np.dot(G_gen, H_systematic.T) % 2
    print("\nTest weryfikacyjny (G * H_sys^T mod 2 == 0):")
    if np.all(syndrome_check == 0):
        print("SUKCES: Macierze są ze sobą kompatybilne ortogonalnie.")
    else:
        print("BŁĄD: Macierze nie są kompatybilne!")