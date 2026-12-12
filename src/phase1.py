# Projet 12 — Phase 1 — combien d'octets venus du sol pour réparer l'oubli ? (11/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 1 — plan v2 » (critiqué par GPT,
# feu vert d'Axel le 11/12/2026).
# Même montage, mêmes graines, mêmes banques, même juge (b7a44157d180527d) que la phase 0b-bis.
# Scénario A (sol aveugle) : U1-k = k images brutes par ancienne classe, réparées à bord par E1 ou E4.
# Scénario B (sol informé, corps descendu) : U2-k = moyennes des traits des MÊMES k images ; U2-tout ;
# U2b-tout = moyenne + variance (traits synthétiques). Plafonds : D (sonde) et U3 = D envoyée en float16.
# Diagnostic : E1 en partant de C2 (anomalie C3 < C1).
# Exploratoire (ajouté le 11/12, hors règles de décision) : U2c = FeTrIL (5 125 octets montants) ;
# SDC = moyennes d'avant la tâche 2 corrigées à bord du glissement (0 octet montant, 0 descendant).
# Choix des réglages sur la VALIDATION, décision sur le TEST. Kaggle : GPU T4, Internet activé.
# Test local : python3 projet12_p1.py --faux

import copy, hashlib, inspect, io, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
GRAINES = [0, 1, 2, 3, 4]
TIRAGES_EN_PLUS = [1, 2]        # robustesse exploratoire : autres tirages de classes, graine 0
EPOQUES_SONDE = 20
BANQUE = 5                      # images par ancienne classe, déjà à bord (0 octet montant)
GRILLE_K = [1, 5, 15, 45, 135, 405]   # images envoyées en plus par ancienne classe
GRILLE_E1 = [(p, lr) for p in (200, 1000) for lr in (0.01, 0.1)]
GRILLE_U2B = [(n, p) for n in (100, 1000) for p in (200, 1000)]
PAR_CLASSE_E1 = 12
OCTETS_IMAGE = 64 * 64 * 3 + 1        # pixels bruts + 1 octet d'étiquette
SEUIL_B90 = 0.90
SEUIL_H2 = 100_000                    # octets (≈ 1 jour de liaison montante de SpIRIT, confiance moyenne)
D_REF, D_TOL = 0.870, 0.07            # récupération de D en phase 0b-bis (test), tolérance
if FAUX:
    EPOQUES, EPOQUES_SONDE, GRAINES, TIRAGES_EN_PLUS = 1, 2, [0, 1], [1]
    GRILLE_K = [1, 5, 15, 45]
    GRILLE_E1 = [(p, lr) for p in (20, 50) for lr in (0.01, 0.1)]
    GRILLE_U2B = [(n, p) for n in (20, 100) for p in (20, 50)]

# ============================== JUGE (figé) ==============================
# Ne pas modifier après l'essai court. Son empreinte est notée dans le résultat.
def juge_precision(predictions, etiquettes, classes_mesurees):
    """Précision sur les images dont l'étiquette est dans classes_mesurees.
    Sans masque : la prédiction est choisie parmi les 10 classes."""
    predictions = np.asarray(predictions); etiquettes = np.asarray(etiquettes)
    garde = np.isin(etiquettes, list(classes_mesurees))
    if garde.sum() == 0:
        raise ValueError("aucune image des classes mesurées")
    return float((predictions[garde] == etiquettes[garde]).mean())

def juge_recuperation(a2_cx, a2_c0, baisse):
    return (a2_cx - a2_c0) / baisse
# ========================================================================
EMPREINTE_JUGE = hashlib.sha256(
    (inspect.getsource(juge_precision) + inspect.getsource(juge_recuperation)).encode()).hexdigest()[:16]
EMPREINTE_ATTENDUE = "b7a44157d180527d"


def charger_eurosat():
    if FAUX:
        rng = np.random.default_rng(0)
        n = 1000
        y = np.repeat(np.arange(10), n // 10)
        x = rng.integers(0, 200, (n, 64, 64, 3), dtype=np.uint8)
        x[..., 0] = np.clip(x[..., 0].astype(int) // 4 + y[:, None, None] * 20, 0, 255)
        return x, y, [f"faux_{i}.jpg" for i in range(n)], [f"classe{i}" for i in range(10)]
    from PIL import Image
    racine = None
    try:
        from torchvision.datasets import EuroSAT
        racine = EuroSAT(root=os.path.join(SORTIE, "donnees"), download=True).root
    except Exception as e:
        print("Téléchargement torchvision impossible :", repr(e)[:200])
    if racine is None or not os.path.isdir(racine):
        for base, dossiers, _ in os.walk("/kaggle/input"):
            if "AnnualCrop" in dossiers and "Forest" in dossiers:
                racine = base; break
    if racine is None:
        raise SystemExit("EuroSAT introuvable : activer Internet ou ajouter le jeu de données en entrée.")
    for base, dossiers, _ in os.walk(racine):
        if "AnnualCrop" in dossiers:
            racine = base; break
    classes = sorted(d for d in os.listdir(racine) if os.path.isdir(os.path.join(racine, d)))
    assert len(classes) == 10, classes
    X, Y, noms = [], [], []
    for c, nom_c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(racine, nom_c))):
            X.append(np.asarray(Image.open(os.path.join(racine, nom_c, f)).convert("RGB")))
            Y.append(c); noms.append(f"{nom_c}/{f}")
    return np.stack(X), np.array(Y), noms, classes


def partager(y):
    """70 / 10 / 20 par classe, graine fixe (identique à l'essai court)."""
    rng = np.random.default_rng(GRAINE_PARTAGE)
    ent, val, test = [], [], []
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx); a, b = int(0.7 * n), int(0.8 * n)
        ent += idx[:a].tolist(); val += idx[a:b].tolist(); test += idx[b:].tolist()
    return np.array(ent), np.array(val), np.array(test)


def tirage_classes(numero):
    """Tirage 0 = celui de l'essai court. Tirages 1, 2 : autres graines, forcément différents."""
    if numero == 0:
        rng = np.random.default_rng(GRAINE_PARTAGE)
        return sorted(rng.choice(10, 5, replace=False).tolist())
    t0 = tirage_classes(0)
    rng = np.random.default_rng(1000 + numero)
    while True:
        t = sorted(rng.choice(10, 5, replace=False).tolist())
        if t != t0 and t != sorted(set(range(10)) - set(t0)):
            return t


MOY = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ECART = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def nouveau_modele(graine):
    from torchvision.models import resnet18, ResNet18_Weights
    torch.manual_seed(graine)
    m = resnet18(weights=None if FAUX else ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(DEV)


@torch.no_grad()
def predire(m, X):
    m.eval()
    return torch.cat([m(X[i:i + 512]).argmax(1) for i in range(0, len(X), 512)]).cpu().numpy()


@torch.no_grad()
def traits(m, X):
    """Sortie du corps (avant la dernière couche), BatchNorm figé."""
    m.eval(); corps = nn.Sequential(*list(m.children())[:-1])
    return torch.cat([corps(X[i:i + 512]).flatten(1) for i in range(0, len(X), 512)])


def entrainer(m, X, Y, epoques, graine, banque=None):
    """Entraînement complet (repris de la phase 0b-bis, sans changement)."""
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(m.parameters(), lr=TAUX, momentum=MOMENTUM)
    taille = LOT if banque is None else 112
    for _ in range(epoques):
        m.train()
        ordre = torch.randperm(len(X), generator=g).to(DEV)
        for i in range(0, len(X), taille):
            j = ordre[i:i + taille]; xb, yb = X[j], Y[j]
            if banque is not None:
                k = torch.randint(0, len(banque[0]), (16,), generator=g).to(DEV)
                xb = torch.cat([xb, banque[0][k]]); yb = torch.cat([yb, banque[1][k]])
            perte = F.cross_entropy(m(xb), yb)
            opt.zero_grad(); perte.backward(); opt.step()


def sonde(F_ent, Y_ent, graine):
    """D : nouvelle dernière couche, entraînée sur l'ENTRAÎNEMENT seul des 10 classes (jamais val ni test)."""
    torch.manual_seed(graine)
    tete = nn.Linear(F_ent.shape[1], 10).to(DEV)
    opt = torch.optim.SGD(tete.parameters(), lr=TAUX, momentum=MOMENTUM)
    g = torch.Generator(device="cpu").manual_seed(graine)
    for _ in range(EPOQUES_SONDE):
        ordre = torch.randperm(len(F_ent), generator=g).to(DEV)
        for i in range(0, len(F_ent), LOT):
            j = ordre[i:i + LOT]
            perte = F.cross_entropy(tete(F_ent[j]), Y_ent[j])
            opt.zero_grad(); perte.backward(); opt.step()
    return tete


def e1_equilibre(tete0, F_neuf, Y_neuf, F_anc, Y_anc, t1, t2, pas, lr, graine):
    """E1 (phase 0b) : poids ET biais des 10 classes réglés sur des lots équilibrés (12 images par classe).
    F_anc = traits des anciennes classes disponibles à bord (banque, + images reçues, ou traits synthétiques)."""
    tete = copy.deepcopy(tete0); tete.train()
    g = torch.Generator(device="cpu").manual_seed(graine)
    opt = torch.optim.SGD(tete.parameters(), lr=lr, momentum=MOMENTUM)
    idx_par_classe = {}
    for c in t1: idx_par_classe[c] = ("a", torch.nonzero(Y_anc == c).flatten())
    for c in t2: idx_par_classe[c] = ("n", torch.nonzero(Y_neuf == c).flatten())
    for _ in range(pas):
        fs, ys = [], []
        for c, (src, idx) in idx_par_classe.items():
            k = idx[torch.randint(0, len(idx), (PAR_CLASSE_E1,), generator=g).to(idx.device)]
            fs.append((F_anc if src == "a" else F_neuf)[k]); ys.append(torch.full((PAR_CLASSE_E1,), c, device=DEV))
        perte = F.cross_entropy(tete(torch.cat(fs)), torch.cat(ys))
        opt.zero_grad(); perte.backward(); opt.step()
    return tete


def moyenne_normalisee(F_):
    """Traits normalisés (longueur 1) AVANT la moyenne (comme E4 / iCaRL)."""
    return F.normalize(F_, dim=1).mean(0)


def f16(t):
    """Aller-retour en float16 : ce qui passe réellement par la liaison."""
    return t.half().float()


def ncm(protos):
    protos = F.normalize(protos, dim=1)
    return lambda F_: F.normalize(F_, dim=1) @ protos.T


def protos_nouvelles(F_neuf, Y_neuf, t2, dim):
    p = torch.zeros(10, dim, device=DEV)
    for c in t2: p[c] = moyenne_normalisee(F_neuf[Y_neuf == c])
    return p


def octets_jpeg(x_u8, indices):
    from PIL import Image
    total = 0
    for i in indices:
        buf = io.BytesIO(); Image.fromarray(x_u8[i]).save(buf, format="JPEG", quality=90)
        total += len(buf.getvalue()) + 1
    return total


def mesure(pred, y, t1, t2):
    return {"anciennes": juge_precision(pred, y, t1), "nouvelles": juge_precision(pred, y, t2),
            "toutes": juge_precision(pred, y, range(10))}


def evaluer(fn, Fv, yv, Ft, yt, t1, t2):
    with torch.no_grad():
        pv = fn(Fv).argmax(1).cpu().numpy(); pt = fn(Ft).argmax(1).cpu().numpy()
    return {"val": mesure(pv, yv, t1, t2), "test": mesure(pt, yt, t1, t2)}


def intervalle(valeurs, n=10_000):
    """Intervalle à 95 % par rééchantillonnage (bootstrap), comme en phase 0."""
    rng = np.random.default_rng(0); v = np.asarray(valeurs, float)
    moy = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def un_run(X, Y, y_np, x_u8, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)          # mêmes banques qu'en phase 0 et 0b
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banque = np.concatenate([ordre[c][:BANQUE] for c in t1])
    # Images envoyées : les suivantes dans le même ordre, donc jamais dans la banque ; ensembles emboîtés.
    envois = {k: np.concatenate([ordre[c][BANQUE:BANQUE + k] for c in t1]) for k in GRILLE_K}
    for k, e in envois.items():
        assert len(e) == k * len(t1) and not (set(e.tolist()) & set(banque.tolist()))
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time()
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "octets": {}, "diag": {}}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)

    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]; dim = Fn.shape[1]
    ev = lambda fn: evaluer(fn, Fv, yv, Ft, yt, t1, t2)
    r["cond"]["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    Fent, Yent = traits(m0, X[ient]), Y[ient]
    tD = sonde(Fent, Yent, graine)
    r["cond"]["D"] = ev(tD)
    tU3 = copy.deepcopy(tD)
    with torch.no_grad():
        tU3.weight.copy_(f16(tU3.weight)); tU3.bias.copy_(f16(tU3.bias))
    r["cond"]["U3"] = ev(tU3)
    octets_corps = 2 * sum(p.numel() for n_, p in m0.named_parameters() if not n_.startswith("fc."))
    r["octets"]["U3"] = {"montants": 2 * (tD.weight.numel() + tD.bias.numel()), "descendants": octets_corps}

    # ---- Témoins à zéro octet : banque de 5 seule ----
    ib = torch.from_numpy(banque).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
    for pas, lr in GRILLE_E1:
        r["cond"][f"U1_k0_E1_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fb, Yb, t1, t2, pas, lr, graine + 5))
    pn = protos_nouvelles(Fn, Yn, t2, dim)
    p0 = pn.clone()
    for c in t1: p0[c] = moyenne_normalisee(Fb[Yb == c])
    r["cond"]["U1_k0_E4"] = ev(ncm(p0))
    r["octets"]["k0"] = {"montants": 0, "jpeg": 0, "descendants": 0}

    # ---- Moyennes « du sol » sur tout l'entraînement de la tâche 1 (scénario B) ----
    moy_tout = {c: f16(moyenne_normalisee(Fent[Yent == c])) for c in t1}

    # ---- Scénario A (U1-k) et scénario B à données égales (U2-k) ----
    for k in GRILLE_K:
        iu = torch.from_numpy(envois[k]).to(DEV); Fu, Yu = traits(m0, X[iu]), Y[iu]
        Fa, Ya = torch.cat([Fb, Fu]), torch.cat([Yb, Yu])
        for pas, lr in GRILLE_E1:
            r["cond"][f"U1_k{k}_E1_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fa, Ya, t1, t2, pas, lr, graine + 5))
        pa = pn.clone()
        for c in t1: pa[c] = moyenne_normalisee(Fa[Ya == c])
        r["cond"][f"U1_k{k}_E4"] = ev(ncm(pa))
        # U2-k : le sol calcule la moyenne des MÊMES k images avec le corps descendu, l'envoie en float16 ;
        # à bord, elle est mélangée à la moyenne de la banque au prorata du nombre d'images.
        pu = pn.clone(); fid = []
        for c in t1:
            m_sol = f16(moyenne_normalisee(Fu[Yu == c]))
            pu[c] = (BANQUE * moyenne_normalisee(Fb[Yb == c]) + k * m_sol) / (BANQUE + k)
            fid.append(F.cosine_similarity(m_sol, moy_tout[c], dim=0).item())
        r["cond"][f"U2_k{k}"] = ev(ncm(pu))
        r["diag"][f"fidelite_k{k}"] = float(np.mean(fid))
        r["octets"][f"k{k}"] = {"montants": k * len(t1) * OCTETS_IMAGE,
                                "jpeg": octets_jpeg(x_u8, envois[k]), "descendants": 0}
    octets_u2 = len(t1) * dim * 2 + len(t1)
    r["octets"]["U2"] = {"montants": octets_u2, "descendants": octets_corps}

    # ---- U2-tout ----
    pt_ = pn.clone()
    for c in t1: pt_[c] = moy_tout[c]
    r["cond"]["U2_tout"] = ev(ncm(pt_))

    # ---- U2b-tout : moyenne + variance diagonale (traits bruts), traits synthétiques, E1 ----
    stats = {c: (f16(Fent[Yent == c].mean(0)), f16(Fent[Yent == c].var(0))) for c in t1}
    r["octets"]["U2b"] = {"montants": 2 * len(t1) * dim * 2 + len(t1), "descendants": octets_corps}
    for n_s, pas in GRILLE_U2B:
        g = torch.Generator(device="cpu").manual_seed(30_000 + graine)
        Fs, Ys = [], []
        for c in t1:
            mu, var = stats[c]
            z = torch.randn(n_s, dim, generator=g).to(DEV)
            Fs.append((mu + var.clamp_min(0).sqrt() * z).clamp_min(0))   # les traits (ReLU + moyenne) sont ≥ 0
            Ys.append(torch.full((n_s,), c, device=DEV))
        Fs, Ys = torch.cat(Fs), torch.cat(Ys)
        r["cond"][f"U2b_n{n_s}_p{pas}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fs, Ys, t1, t2, pas, 0.01, graine + 7))

    # ---- EXPLORATOIRE (ajouté le 11/12 après le compte rendu de Gemini, hors règles de décision) ----
    # U2c-tout = FeTrIL (Petit et al., WACV 2023, arXiv 2211.13131) : pseudo-traits d'une ancienne classe cp
    # = vrais traits de la nouvelle classe cn la plus proche + μ(cp) − μ(cn). Le sol n'envoie que μ(cp)
    # (traits bruts, float16) : mêmes 5 125 octets que U2. Réparation à bord : E1.
    mu_old = {c: f16(Fent[Yent == c].mean(0)) for c in t1}
    mu_new = {c: Fn[Yn == c].mean(0) for c in t2}
    Fp, Yp = [], []
    for c in t1:
        cn = max(t2, key=lambda d: F.cosine_similarity(mu_old[c], mu_new[d], dim=0).item())
        Fp.append(Fn[Yn == cn] + mu_old[c] - mu_new[cn]); Yp.append(torch.full((int((Yn == cn).sum()),), c, device=DEV))
    Fp, Yp = torch.cat(Fp), torch.cat(Yp)
    for pas, lr in GRILLE_E1:
        r["cond"][f"U2c_E1_p{pas}_lr{lr}"] = ev(e1_equilibre(m0.fc, Fn, Yn, Fp, Yp, t1, t2, pas, lr, graine + 8))
    # SDC (Yu et al., CVPR 2020, arXiv 2004.00440) : 0 octet montant, 0 octet descendant. Le satellite garde
    # à bord les moyennes des anciennes classes calculées avec le corps d'AVANT la tâche 2 (5 × 512 float16,
    # stockage 5 125 octets), puis les déplace selon le glissement observé sur les images neuves.
    Fent1_m1 = traits(m1, X[i1]); Y1 = Y[i1]
    p_m1 = {c: f16(moyenne_normalisee(Fent1_m1[Y1 == c])) for c in t1}
    n1 = F.normalize(traits(m1, X[i2]), dim=1); n0 = F.normalize(Fn, dim=1); glis = n0 - n1
    r["cond"]["SDC_sans_compensation"] = ev(ncm(torch.stack([p_m1[c] if c in t1 else pn[c] for c in range(10)])))
    for sigma in (0.1, 0.3, 1.0):
        ps = pn.clone()
        for c in t1:
            w = torch.exp(-((n1 - p_m1[c]) ** 2).sum(1) / (2 * sigma ** 2))
            ps[c] = p_m1[c] + (w[:, None] * glis).sum(0) / w.sum().clamp_min(1e-12)
        r["cond"][f"SDC_s{sigma}"] = ev(ncm(ps))
    del Fent1_m1, n1, n0, glis

    # ---- Diagnostic : anomalie C3 < C1 — E1 en partant de C2 (replay), mêmes lots ----
    m2 = copy.deepcopy(m1); entrainer(m2, X[i2], Y[i2], EPOQUES, graine + 1, banque=(X[ib], Y[ib]))
    Fn2, Fv2, Ft2, Fb2 = traits(m2, X[i2]), traits(m2, Xv), traits(m2, Xt), traits(m2, X[ib])
    for pas, lr in GRILLE_E1:
        t_ = e1_equilibre(m2.fc, Fn2, Yn, Fb2, Yb, t1, t2, pas, lr, graine + 5)
        r["cond"][f"DIAG_C2_E1_p{pas}_lr{lr}"] = evaluer(t_, Fv2, yv, Ft2, yt, t1, t2)
    r["cond"]["DIAG_C2"] = evaluer(m2.fc, Fv2, yv, Ft2, yt, t1, t2)
    del m2

    for part in ("val", "test"):
        a1 = r["A1"][part]["anciennes"]; a0 = r["cond"]["C0"][part]["anciennes"]
        r[f"baisse_{part}"] = 100 * (a1 - a0)
        for v in r["cond"].values():
            v[part]["recuperation"] = juge_recuperation(v[part]["anciennes"], a0, a1 - a0) if a1 > a0 else None
        rD = r["cond"]["D"][part]["recuperation"]
        for v in r["cond"].values():
            rc = v[part]["recuperation"]
            v[part]["part_plafond"] = rc / rD if (rc is not None and rD and rD > 0.05) else None
    r["duree_min"] = (time.time() - t0) / 60
    return r


def main():
    assert EMPREINTE_JUGE == EMPREINTE_ATTENDUE, f"juge modifié : {EMPREINTE_JUGE}"
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    x, y, noms, classes = charger_eurosat()
    ent, val, test = partager(y)
    # test du juge et des fuites (repris de la phase 0) ; les images envoyées viennent de l'entraînement
    hasard = np.random.default_rng(1).integers(0, 10, len(test))
    assert FAUX or 0.07 < juge_precision(hasard, y[test], range(10)) < 0.13
    assert juge_precision(y[test], y[test], range(10)) == 1.0
    h = lambda i: hashlib.md5(x[i].tobytes()).hexdigest()
    ht = {h(i) for i in test}
    assert not ({noms[i] for i in test} & {noms[i] for i in ent}) and not any(h(i) in ht for i in ent)
    X = ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "faux": FAUX, "empreinte_juge": EMPREINTE_JUGE, "classes": classes, "runs": []}
    plan = [(0, g) for g in GRAINES] + [(t, 0) for t in TIRAGES_EN_PLUS]
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"=== Run {n}/{len(plan)} : tirage {tirage}, graine {graine}", flush=True)
        r = un_run(X, Y, y, x, ent, val, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r)
        print(f"  baisse test={r['baisse_test']:.1f} pts  D={100 * r['cond']['D']['test']['recuperation']:.1f} %  "
              f"durée={r['duree_min']:.1f} min", flush=True)

    # ======================= SYNTHÈSE (tirage 0, 5 graines) =======================
    princ = [r for r in res["runs"] if r["tirage"] == 0]
    autres = [r for r in res["runs"] if r["tirage"] != 0]
    cles = list(princ[0]["cond"])
    def moy_val(k): return float(np.mean([r["cond"][k]["val"]["recuperation"] for r in princ]))
    def parts(k, runs=princ): return [r["cond"][k]["test"]["part_plafond"] for r in runs]

    # Choix sur la VALIDATION : pour chaque budget, la meilleure réparation à bord (E1 réglé, ou E4)
    budgets = [0] + GRILLE_K
    choix_U1 = {b: max([c for c in cles if c.startswith(f"U1_k{b}_")], key=moy_val) for b in budgets}
    choix_U2b = max([c for c in cles if c.startswith("U2b_")], key=moy_val)
    choix_diag = max([c for c in cles if c.startswith("DIAG_C2_E1_")], key=moy_val)
    choix_U2c = max([c for c in cles if c.startswith("U2c_")], key=moy_val)
    choix_SDC = max([c for c in cles if c.startswith("SDC_s") and "sans" not in c], key=moy_val)
    o0 = princ[0]["octets"]

    def ligne(k):
        ps = parts(k)
        if any(p is None for p in ps): return {"part": None, "ic95": [None, None]}
        m_, lo, hi = intervalle(ps)
        return {"part": m_, "ic95": [lo, hi],
                "anciennes": float(np.mean([r["cond"][k]["test"]["anciennes"] for r in princ])),
                "nouvelles": float(np.mean([r["cond"][k]["test"]["nouvelles"] for r in princ])),
                "val_recup": moy_val(k)}

    table = []
    for b in budgets:
        lu1 = ligne(choix_U1[b])
        row = {"k": b, "octets_bruts": o0[f"k{b}"]["montants"],
               "octets_jpeg": float(np.mean([r["octets"][f"k{b}"]["jpeg"] for r in princ])),
               "U1_choix": choix_U1[b], "U1": lu1}
        if b > 0:
            row["U2"] = ligne(f"U2_k{b}")
            paires = list(zip(parts(f"U2_k{b}"), parts(choix_U1[b])))
            if any(p is None for pr in paires for p in pr):     # D ne récupère presque rien : non calculable
                row["diff_U2_moins_U1"] = {"moy": None, "ic95": [None, None]}
            else:
                m_, lo, hi = intervalle([p2 - p1 for p2, p1 in paires])
                row["diff_U2_moins_U1"] = {"moy": m_, "ic95": [lo, hi]}
            row["fidelite"] = float(np.mean([r["diag"][f"fidelite_k{b}"] for r in princ]))
        table.append(row)
    autres_lignes = {"C0": ligne("C0"), "D": ligne("D"), "U3": ligne("U3"), "U2_tout": ligne("U2_tout"),
                     "U2b_tout": {**ligne(choix_U2b), "choix": choix_U2b},
                     "DIAG_C2": ligne("DIAG_C2"), "DIAG_C2_E1": {**ligne(choix_diag), "choix": choix_diag},
                     "EXPLO_U2c_FeTrIL": {**ligne(choix_U2c), "choix": choix_U2c},
                     "EXPLO_SDC_sans_comp": ligne("SDC_sans_compensation"),
                     "EXPLO_SDC": {**ligne(choix_SDC), "choix": choix_SDC}}

    # ---- B90 (scénario A, octets bruts) ----
    b90 = next((row for row in table if row["k"] > 0 and row["U1"]["ic95"][0] is not None
                and row["U1"]["ic95"][0] >= SEUIL_B90), None)
    if b90 is None:
        h2 = "H2 TIENT : la réparation par images plafonne sous 90 % du plafond (B90 non atteint)"
    elif b90["octets_bruts"] <= SEUIL_H2:
        h2 = f"H2 PERDUE : B90 = {b90['octets_bruts']} octets ≤ {SEUIL_H2} (une poignée d'images suffit)"
    else:
        h2 = f"H2 TIENT : B90 = {b90['octets_bruts']} octets > {SEUIL_H2}"
    # ---- H1 (à données égales) ----
    lignes_k = [row for row in table if row["k"] > 0]
    n_k = len(lignes_k)
    calc = [row for row in lignes_k if row["diff_U2_moins_U1"]["moy"] is not None]
    tient = sum(row["diff_U2_moins_U1"]["ic95"][0] >= -0.05 for row in calc)
    perd = sum(row["diff_U2_moins_U1"]["ic95"][1] < -0.05 for row in calc)
    if len(calc) < n_k: h1 = "H1 NON CALCULABLE (la sonde D ne récupère presque rien)"
    elif tient >= n_k - 1: h1 = f"H1 TIENT ({tient}/{n_k} budgets : U2-k ≥ U1-k − 5 points)"
    elif perd >= n_k // 2: h1 = f"H1 PERDUE ({perd}/{n_k} budgets : U2-k < U1-k − 5 points)"
    else: h1 = f"H1 INDÉTERMINÉE (tient {tient}/{n_k}, perdue {perd}/{n_k})"
    # ---- Garde-fous ----
    alertes = []
    if min(r["baisse_test"] for r in res["runs"]) < 15: alertes.append("INVALIDE : baisse < 15 points")
    mD = float(np.mean([r["cond"]["D"]["test"]["recuperation"] for r in princ]))
    if abs(mD - D_REF) > D_TOL: alertes.append(f"D = {100 * mD:.1f} %, à plus de 7 points de 87 % : ne pas conclure")
    u3 = autres_lignes["U3"]["part"]
    if u3 is None or not 0.97 <= u3 <= 1.03: alertes.append(f"BUG PROBABLE : U3 = {u3} du plafond (attendu ~1)")
    # ---- Robustesse (exploratoire) ----
    robust = {}
    for r in autres:
        k90 = next((b for b in GRILLE_K if (r["cond"][choix_U1[b]]["test"]["part_plafond"] or 0) >= SEUIL_B90), None)
        signes = sum((r["cond"][f"U2_k{b}"]["test"]["part_plafond"] or 0) - (r["cond"][choix_U1[b]]["test"]["part_plafond"] or 0) >= -0.05
                     for b in GRILLE_K)
        robust[f"tirage{r['tirage']}"] = {"k_90": k90, "U2_ge_U1_moins5": f"{signes}/{len(GRILLE_K)}",
                                          "parts_U1": {b: r["cond"][choix_U1[b]]["test"]["part_plafond"] for b in budgets}}
    res.update({"choix_U1": choix_U1, "choix_U2b": choix_U2b, "table": table, "autres": autres_lignes,
                "B90": b90 and {"k": b90["k"], "octets_bruts": b90["octets_bruts"], "octets_jpeg": b90["octets_jpeg"]},
                "H1": h1, "H2": h2, "alertes": alertes, "robustesse_exploratoire": robust,
                "octets_U2": o0["U2"], "octets_U2b": o0["U2b"], "octets_U3": o0["U3"]})
    with open(os.path.join(SORTIE, "p12_phase1.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False)

    pc = lambda v: "  —  " if v is None else f"{100 * v:5.1f}"
    print("\n================ PHASE 1 — SYNTHÈSE (test, tirage 0, 5 graines) ================")
    print("Part du plafond D = récupération / récupération(D), par graine. IC95 par rééchantillonnage.")
    print(f"{'k':>4} {'octets bruts':>12} {'jpeg':>10} | {'U1 (choix)':28s} {'part':>6} {'IC95':>15} | "
          f"{'U2-k':>6} {'IC95':>15} | {'U2−U1':>6} {'IC95':>15} | fid.")
    for row in table:
        u1 = row["U1"]
        s = (f"{row['k']:>4} {row['octets_bruts']:>12} {row['octets_jpeg']:>10.0f} | {row['U1_choix']:28s} "
             f"{pc(u1['part']):>6} [{pc(u1['ic95'][0])};{pc(u1['ic95'][1])}]")
        if "U2" in row:
            u2, d = row["U2"], row["diff_U2_moins_U1"]
            s += (f" | {pc(u2['part']):>6} [{pc(u2['ic95'][0])};{pc(u2['ic95'][1])}] | {pc(d['moy']):>6} "
                  f"[{pc(d['ic95'][0])};{pc(d['ic95'][1])}] | {row['fidelite']:.3f}")
        print(s)
    for k, v in autres_lignes.items():
        print(f"{k:12s} part={pc(v['part'])}  IC95=[{pc(v['ic95'][0])};{pc(v['ic95'][1])}]" +
              (f"  choix={v['choix']}" if "choix" in v else ""))
    print(f"Octets U2 : {o0['U2']}  |  U2b : {o0['U2b']}  |  U3 : {o0['U3']}  (descendants = corps en float16)")
    print("B90 (scénario A) :", res["B90"])
    print(h1); print(h2)
    print("ALERTES :", alertes or "aucune")
    print("Robustesse (exploratoire) :", json.dumps(robust, ensure_ascii=False))
    print("\nJSON compact (archivage) :")
    compact = {k: res[k] for k in ("H1", "H2", "B90", "alertes", "choix_U1", "choix_U2b", "table", "autres",
                                   "octets_U2", "octets_U2b", "octets_U3", "robustesse_exploratoire")}
    compact["runs"] = [{"tirage": r["tirage"], "graine": r["graine"], "baisse_test": round(r["baisse_test"], 2),
                        "D_test": round(r["cond"]["D"]["test"]["recuperation"], 4),
                        "parts_test": {k: (None if v["test"]["part_plafond"] is None else round(v["test"]["part_plafond"], 4))
                                       for k, v in r["cond"].items()}} for r in res["runs"]]
    print(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
