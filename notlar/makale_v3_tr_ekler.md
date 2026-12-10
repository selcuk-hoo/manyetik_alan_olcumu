# makale_v3_tr: dergi metninden çıkarılan iki ek (2026-12-10)

Hazırlayan: Claude (Anthropic yapay zekâ asistanı).
Makale PRAB (revtex4-2) biçimine çevrilirken iç kullanım için olan iki ek makaleden çıkarıldı ve buraya
olduğu gibi (LaTeX) taşındı:
- "Hakem sorularının cevaplandığı yerler": cevap mektubu yazılırken kullanılacak.
- "Kaynaklar ve reprodüksiyon": sayıların hangi betikten geldiği, hangilerinin v2'den alınıp yeniden koşulmadığı.

Bölüm ve tablo numaraları dergi biçiminde değişti; eşlemedeki numaralar eski (article) biçimdendir.

```latex
\section{Hakem sorularının cevaplandığı yerler}
\begin{table}[tb]
\centering
\small
\begin{tabularx}{\linewidth}{lL}
\toprule
Soru & Bu taslakta \\
\midrule
A1. Saptırıcı alan ve roll hataları ($10^{-4}$, 0.1~mrad, 400~$\mu$m) & Bölüm 3.4--3.5 (gizlenme, polarite çevirme),
 4.2 (kaymalar), Tablo~\ref{tab:gerek} \\
A2. Uzaklığa bağlı (ATL) kayma; spin uzun dalgaları da bastırır mı? & Bölüm 4.3 (uzun dalgalı kayma, BPM montajı) \\
A3. Elektrostatik ve manyetik düzelticilerin farkı & Bölüm 3.6 \\
A4. Makale çok uzun & Kısaltıldı; ayrıntılar eklerde \\
B1. Örgü şekli yok & Şekil~\ref{fig:optik}, Tablo~\ref{tab:halka} \\
B2. Simetrik/antisimetrik tanımları geç geliyor & Bölüm 3.2, en başta \\
B3. Düşük SVD modlarının simetrik olduğunun açıklaması & Denklem~\eqref{eq:tan}, Şekil~\ref{fig:mod}, Ek~\ref{ek:turetme} \\
B4. Yöntem tek paragrafta; algoritma ve başarım & Bölüm 4.1 (algoritma), 4.2--4.3 ve 5 (başarım) \\
\bottomrule
\end{tabularx}
\end{table}

\section{Kaynaklar ve reprodüksiyon}
\label{ek:kaynak}
Sayılar şu koşulardan gelir (\texttt{revizyon/} altında):
yön simetrisi, simetrik/antisimetrik kazançlar, normalize ayrışma, saptırıcı kör yönleri
\texttt{tests/teshis\_yon\_paritesi.py} (bu taslak için yeniden koşuldu); EDM kanalındaki parçalar ve
düzeltme artıkları (Bölüm~\ref{sec:spin}; 12 desen) \texttt{tests/teshis\_sim\_antisim\_spin.py};
polarite çevirmeli birleşik senaryo (Tablo~\ref{tab:birlesik}) \texttt{birlesik\_senaryo\_v2.py}, yanlılık ek
koşusu \texttt{birlesik\_yanlilik.py};
$\sigma_d$ taraması, polariteye bağlı kayma, $\eta$, saptırıcı kaymaları \texttt{kusurlu\_polarite.py};
rastgele/polariteye bağlı ayrımı \texttt{tests/teshis\_yanlilik.py}, \texttt{tests/teshis\_genlik\_tarama.py};
manyetik merkez kayması \texttt{tests/teshis\_manyetik\_merkez.py}; başıboş alan
\texttt{tests/teshis\_basibos\_alan.py}, \texttt{teshis\_basibos\_duzeltme.py}, \texttt{teshis\_basibos\_cerceve.py}.
Spin kanalları ($ss$, $sa$, $as$, $aa$), Tablo~\ref{tab:montaj}, bir haftalık senaryo, saptırıcı birinci mertebe ve
düzeltici türü v2 taslağının (Kasım 2026) sonuçlarıdır; bu taslak için yeniden koşulmadı.

```
