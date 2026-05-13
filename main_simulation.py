"""
Krok 4: Symulacja Monte Carlo i wykresy wydajności (BER vs SNR).
Plik: main_simulation.py
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Wymuszamy standardowe okienko systemowe
import matplotlib.pyplot as plt

# Importujemy nasze moduły z poprzednich kroków
from ldpc_matrices import generate_valid_matrices
from ldpc_channel import transmit_through_channel, bpsk_modulate, awgn_channel
from ldpc_decoder import min_sum_decode


def run_uncoded_simulation(snr_db, k_bits, target_errors=50):
    """
    Symuluje transmisję bez kodowania (tylko BPSK + AWGN) dla punktu odniesienia.
    Sprawność kodu (rate) wynosi 1.
    """
    err_bits = 0
    total_bits = 0
    err_frames = 0

    while err_frames < target_errors:
        # 1. Generowanie wiadomości
        msg = np.random.randint(0, 2, k_bits)

        # 2. Modulacja i kanał (Rate = 1.0 dla braku kodowania)
        modulated = bpsk_modulate(msg)
        received, _ = awgn_channel(modulated, snr_db, rate=1.0)

        # 3. Twarda decyzja odbiornika (ponad 0 to bit '0', poniżej 0 to bit '1')
        decoded_msg = (received < 0).astype(int)

        # 4. Zliczanie błędów
        errors = np.sum(msg != decoded_msg)
        if errors > 0:
            err_frames += 1
            err_bits += errors

        total_bits += k_bits

    ber = err_bits / total_bits
    return ber


def run_ldpc_simulation(snr_db, H, G, target_errors=50, max_iter=20):
    """
    Symuluje pełną transmisję z kodowaniem LDPC.
    """
    k_bits = G.shape[0]

    err_bits = 0
    total_bits = 0
    err_frames = 0

    while err_frames < target_errors:
        # 1. Generowanie wiadomości
        msg = np.random.randint(0, 2, k_bits)

        # 2. Transmisja przez cały łańcuch (Koder -> Modulator -> AWGN -> LLR)
        record = transmit_through_channel(msg, G, snr_db)

        # 3. Dekodowanie Min-Sum
        decoded_codeword, _, _ = min_sum_decode(record.llr, H, max_iter)

        # Ponieważ G = [I | P^T], bity informacyjne to pierwsze k bitów słowa kodowego
        decoded_msg = decoded_codeword[:k_bits]

        # 4. Zliczanie błędów (tylko w bitach informacyjnych)
        errors = np.sum(msg != decoded_msg)
        if errors > 0:
            err_frames += 1
            err_bits += errors

        total_bits += k_bits

    ber = err_bits / total_bits
    return ber


if __name__ == "__main__":
    print("=== Rozpoczęcie symulacji systemu LDPC ===")

    # --- Konfiguracja systemu ---
    # Zwiększamy nieco macierz, by kod miał szansę zadziałać.
    # n=64, d_v=3, d_c=4 -> m=48, k=16, Rate = 1/4
    n_bits = 64
    d_v = 3
    d_c = 4

    print(f"Generowanie macierzy (n={n_bits}, d_v={d_v}, d_c={d_c})...")
    H, _, G, _ = generate_valid_matrices(n_bits, d_v, d_c)
    k_bits = G.shape[0]
    print(f"Gotowe! Długość wiadomości k = {k_bits} bitów. Sprawność kodu R = {k_bits / n_bits:.2f}\n")

    # --- Parametry symulacji ---
    snr_range_db = np.arange(0.0, 6.5, 0.5)
    target_fer = 50  # Zbieramy 50 błędnych ramek dla każdego punktu SNR

    ber_uncoded_list = []
    ber_ldpc_list = []

    print("Rozpoczynamy pętlę Monte Carlo (to może chwilę potrwać)...")
    print(f"{'SNR (dB)':<10} | {'BER Uncoded':<15} | {'BER LDPC':<15}")
    print("-" * 45)

    for snr in snr_range_db:
        # Symulacja bez kodowania
        ber_u = run_uncoded_simulation(snr, k_bits, target_errors=target_fer)
        ber_uncoded_list.append(ber_u)

        # Symulacja z kodowaniem LDPC
        ber_l = run_ldpc_simulation(snr, H, G, target_errors=target_fer)
        ber_ldpc_list.append(ber_l)

        print(f"{snr:<10.1f} | {ber_u:<15.5e} | {ber_l:<15.5e}")

    print("\nSymulacja zakończona. Generowanie wykresu...")

    # --- Rysowanie wykresu ---
    plt.figure(figsize=(10, 6))

    # Oś Y w skali logarytmicznej
    plt.semilogy(snr_range_db, ber_uncoded_list, 'k--o', label='Brak kodowania (BPSK)')
    plt.semilogy(snr_range_db, ber_ldpc_list, 'b-s', label=f'LDPC (Min-Sum), R={k_bits / n_bits:.2f}')

    plt.title('Wydajność kodu LDPC w kanale AWGN')
    plt.xlabel('$E_b/N_0$ (dB)')
    plt.ylabel('Bit Error Rate (BER)')

    # Dokładna siatka do odczytywania wartości
    plt.grid(True, which="both", ls="--", color='gray', alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.show()