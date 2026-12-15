# Projet 12 — Phase 5 — garder les erreurs, éviter l'atypique (14/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 5 — plan v2 » (critiqué par GPT,
# feu vert d'Axel le 14/12/2026).
# Même montage, même découpage, même juge (b7a44157d180527d) que les phases 0 à 4.
# Vue V-c8mix : carte de dérive apprise à bord sur UN flux mélangé non étiqueté, réduite au rang 8 (27 668 octets
# descendants avec la tête). V-vraie : borne. Règles : R-hasard, R-typerr (mal classées ET sous la distance médiane
# au centre de la classe), R-erreurs, R-typ, R-sansfacile-q (q = 10, 20, 40).
# Hypothèse principale (une seule) : H9 = R-typerr · V-c8mix − R-hasard, k = 15, tirage 0 (graines 25 à 34).
# Généralisation : tirage 1 (graines 35 à 39) et tirage 2 (graines 40 à 44).
# Kaggle : GPU T4, Internet activé. Test local : python3 projet12_p5.py --faux   (un seul passage : --essai)

import copy, hashlib, inspect, io, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
ESSAI = "--essai" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
PLAN_PASSAGES = [(0, g) for g in range(25, 35)] + [(1, g) for g in range(35, 40)] + [(2, g) for g in range(40, 45)]
EPOQUES_SONDE = 20
BANQUE = 5
GRILLE_K = [15, 45]
K_DECIDE = 15
E1_FIXE = (200, 0.01)
PAR_CLASSE_E1 = 12
FLUX_MAX = 5000
PART_VALID_CARTE = 0.10
GRILLE_RIDGE = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
RANGS = [2, 4, 8, 16, 64, 512]
RANG_SEL = 8
QS = [10, 20, 40]
N_REF = 20
SEUIL = 0.03
D_REF, D_TOL = 0.870, 0.07
D_MOINS_C0_MIN = 0.20
PLAFOND_MIN = 45
OCTETS_CORPS = 11_176_512 * 2
VUES = ["c8mix", "vraie"]
CONDITIONS = [("typerr", "c8mix"), ("typerr", "vraie"), ("typ", "c8mix"), ("typ", "vraie"),
              ("sansfacile20", "c8mix"), ("sansfacile20", "vraie"), ("erreurs", "c8mix"),
              ("sansfacile10", "c8mix"), ("sansfacile40", "c8mix")]
if FAUX:
    EPOQUES, EPOQUES_SONDE = 1, 2
    PLAN_PASSAGES = [(0, 25), (0, 26), (0, 27), (1, 35), (1, 36), (2, 40)]
    GRILLE_K, K_DECIDE, E1_FIXE, N_REF, FLUX_MAX = [2, 5], 2, (20, 0.01), 5, 300
    D_MOINS_C0_MIN = -1.0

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



# =========================== REPRIS DES PHASES 2 ET 4 ===========================
def rangs(v):
    v = np.asarray(v, float); o = np.argsort(v, kind="stable"); r = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        r[o[i:j + 1]] = (i + j) / 2.0; i = j + 1
    return r


def spearman(a, b):
    ra, rb = rangs(a), rangs(b)
    if ra.std() == 0 or rb.std() == 0: return None
    return float(np.corrcoef(ra, rb)[0, 1])


# =========================== CARTE DE DÉRIVE ===========================
def _ridge(X1, X0, lam_rel):
    """Ridge avec biais : X0 ≈ X1 @ W + b. lam_rel est relatif à la trace (échelle des traits). Calcul en float64."""
    m1, m0 = X1.mean(0), X0.mean(0)
    A, B = X1 - m1, X0 - m0
    G = A.T @ A
    lam = lam_rel * float(torch.trace(G)) / G.shape[0]
    W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype, device=G.device), A.T @ B)
    return W, m0 - m1 @ W


def ajuster_carte(F1, F0, graine):
    """Choisit la force de la ridge sur 10 % du flux mis de côté (erreur quadratique), puis réajuste sur tout le flux.
    La carte passe par la liaison en float16 : on fait l'aller-retour."""
    X1, X0 = F1.double().cpu(), F0.double().cpu()
    n = len(X1); g = torch.Generator().manual_seed(70_000 + graine)
    o = torch.randperm(n, generator=g); nv = max(1, int(PART_VALID_CARTE * n))
    iv, ia = o[:nv], o[nv:]
    erreurs = {}
    for lam in GRILLE_RIDGE:
        W, b = _ridge(X1[ia], X0[ia], lam)
        erreurs[lam] = float(((X1[iv] @ W + b - X0[iv]) ** 2).mean())
    lam = min(GRILLE_RIDGE, key=lambda l: (erreurs[l], l))
    W, b = _ridge(X1, X0, lam)
    return {"W": W.float().half().float().to(DEV), "b": b.float().half().float().to(DEV),
            "lam": lam, "erreurs_validation": erreurs, "n_flux": n}


def appliquer(carte, F1, rang=None):
    W = carte["W"]
    if rang is not None and rang < min(W.shape):
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        W = (U[:, :rang] * S[:rang]) @ Vh[:rang]
    return F1 @ W + carte["b"]


def octets_carte(dim, rang=None):
    """Carte pleine : (dim × dim + dim) nombres ; réduite au rang r : r × (2 dim) + dim. 2 octets chacun (float16)."""
    if rang is None or rang >= dim: return (dim * dim + dim) * 2
    return (rang * 2 * dim + dim) * 2


def r2(Fe, Fv):
    return float(1 - ((Fe - Fv) ** 2).sum() / ((Fv - Fv.mean(0)) ** 2).sum())


# =========================== VUE : PRÉDICTION ET MARGE ===========================
def notes_vue(vue, Fvue, tete_cur, tete_avant, t1):
    """Notes par classe selon la vue. V-avant : tête d'avant, restreinte aux 5 anciennes classes (comme BADGE en
    phase 2), dans l'espace du corps d'avant. Les autres vues : tête actuelle (10 classes), espace du corps actuel.
    Renvoie (notes, classes_des_colonnes)."""
    with torch.no_grad():
        if vue == "avant":
            return tete_avant(Fvue)[:, t1], torch.tensor(t1, device=DEV)
        return tete_cur(Fvue), torch.arange(10, device=DEV)


def pred_marge(notes, cols, y):
    """Classe prédite et marge = note de la vraie classe − meilleure autre note."""
    pred = cols[notes.argmax(1)]
    pos = torch.nonzero(cols[None, :] == y[:, None])[:, 1]
    vraie = notes.gather(1, pos[:, None]).squeeze(1)
    autre = notes.clone(); autre.scatter_(1, pos[:, None], float("-inf"))
    return pred, vraie - autre.max(1).values


# =========================== TIRAGE (phase 4) ===========================
def tirer(cand, k, reste, rng):
    """Au hasard parmi cand (sans remise) ; s'il en manque, on prend tout cand et on complète au hasard dans reste."""
    cand = np.asarray(cand, int); reste = np.asarray(reste, int)
    if len(cand) >= k:
        return rng.permutation(cand)[:k].tolist(), 0
    comp = rng.permutation(reste)[:k - len(cand)].tolist()
    return cand.tolist() + comp, len(comp)


# =========================== PORTRAIT (toujours dans les VRAIS traits actuels) ===========================
def portrait_classe(loc, Fn0_c, mu_c, mal_c, marge_c):
    l = torch.tensor(loc, dtype=torch.long, device=DEV)
    Fs = Fn0_c[l]
    dist = float((Fs - mu_c).norm(dim=1).mean())
    div = float(torch.pdist(Fs).mean()) if len(loc) > 1 else 0.0
    return {"distance_moyenne": dist, "part_mal_classees": float(mal_c[l].float().mean()),
            "marge_moyenne": float(marge_c[l].mean()), "diversite": div}


PROPRIETES = ["distance_moyenne", "part_mal_classees", "marge_moyenne", "diversite"]


def moyenne_portraits(ps):
    return {p: float(np.mean([x[p] for x in ps])) for p in PROPRIETES}


# =========================== MESURES PAR CLASSE ===========================
def evaluer2(fn, Fv, yv, Ft, yt, t1, t2):
    """Comme evaluer (phase 2) + précision par ancienne classe et destination des erreurs (test)."""
    with torch.no_grad():
        pv = fn(Fv).argmax(1).cpu().numpy(); pt = fn(Ft).argmax(1).cpu().numpy()
    out = {"val": mesure(pv, yv, t1, t2), "test": mesure(pt, yt, t1, t2)}
    out["test"]["par_classe"] = {int(c): juge_precision(pt, yt, [c]) for c in t1}
    anc = np.isin(yt, t1); err = anc & (pt != yt)
    out["test"]["erreurs_vers_anciennes"] = float(np.isin(pt[err], t1).mean()) if err.any() else None
    return out, (pt[anc] == yt[anc])




# =========================== RÈGLES DE LA PHASE 5 (dans une classe) ===========================
def choisir5(regle, k, pred_c, marge_c, dist_c, c, rng):
    """pred_c, marge_c : selon la vue (tête actuelle). dist_c : distance au centre de la classe dans la vue."""
    n = len(pred_c); tous = np.arange(n)
    mal = (pred_c != c).cpu().numpy()
    d = dist_c.cpu().numpy(); sous = d <= np.median(d)
    if regle == "hasard":
        return rng.permutation(n)[:k].tolist(), 0
    if regle == "erreurs":
        return tirer(tous[mal], k, tous[~mal], rng)
    if regle == "typ":
        return tirer(tous[sous], k, tous[~sous], rng)
    if regle == "typerr":
        cand = tous[mal & sous]
        if len(cand) >= k: return rng.permutation(cand)[:k].tolist(), 0
        reste1 = tous[sous & ~mal]; reste2 = tous[~sous]
        pris = cand.tolist(); manque = k - len(pris)
        a = rng.permutation(reste1)[:manque].tolist(); pris += a; manque -= len(a)
        if manque > 0: pris += rng.permutation(reste2)[:manque].tolist()
        return pris, k - len(cand)
    if regle.startswith("sansfacile"):
        q = int(regle[len("sansfacile"):])
        n_ret = int(round(q / 100 * n))
        o = np.argsort(-marge_c.cpu().numpy(), kind="stable")      # marges les plus fortes d'abord
        garde = o[n_ret:]
        return rng.permutation(garde)[:k].tolist(), 0
    raise ValueError(regle)


# =========================== UN PASSAGE ===========================
def un_run(X, Y, y_np, x_u8, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banque = np.concatenate([ordre[c][:BANQUE] for c in t1])
    sol, flux_anc = {}, {}
    for c in t1:
        reste = ordre[c][BANQUE:]; h = len(reste) // 2
        sol[c], flux_anc[c] = reste[:h], reste[h:]
    interdits = set(banque.tolist()) | set(val.tolist()) | set(test.tolist())
    tout_sol = set(np.concatenate(list(sol.values())).tolist())
    tout_fa = set(np.concatenate(list(flux_anc.values())).tolist())
    assert not (tout_sol & interdits) and not (tout_fa & interdits) and not (tout_sol & tout_fa)
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time()
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "octets": {}, "choix": {}, "complements": {},
         "portrait": {}, "vue": {}, "carte": {}}
    correct = {}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)
    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]
    ev = lambda fn: evaluer2(fn, Fv, yv, Ft, yt, t1, t2)
    r["cond"]["C0"], correct["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    r["cond"]["D"], correct["D"] = ev(sonde(traits(m0, X[ient]), Y[ient], graine))
    ib = torch.from_numpy(banque).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
    e1 = lambda Fa, Ya: e1_equilibre(m0.fc, Fn, Yn, Fa, Ya, t1, t2, *E1_FIXE, graine + 5)
    tete_cur = e1(Fb, Yb)
    r["cond"]["k0"], correct["k0"] = ev(tete_cur)

    # ---- Un seul flux mélangé, non étiqueté (moitié flux des anciennes classes + images de la tâche 2) ----
    g_flux = np.random.default_rng(40_000 + graine)
    melange = np.concatenate([np.array(sorted(tout_fa)), ent2])
    flux = g_flux.permutation(melange)[:FLUX_MAX]
    assert not (set(flux.tolist()) & (tout_sol | interdits))
    itf = torch.from_numpy(flux).to(DEV)
    carte = ajuster_carte(traits(m1, X[itf]), traits(m0, X[itf]), graine)
    r["carte"] = {"lam": carte["lam"], "n_flux": carte["n_flux"], "erreurs_validation": carte["erreurs_validation"],
                  "part_anciennes_dans_flux": float(np.isin(y_np[flux], t1).mean())}

    # ---- Réservoir du sol ----
    F1s = {c: traits(m1, X[torch.from_numpy(sol[c]).to(DEV)]) for c in t1}
    F0s = {c: traits(m0, X[torch.from_numpy(sol[c]).to(DEV)]) for c in t1}
    Fvue = {"vraie": F0s, "c8mix": {c: appliquer(carte, F1s[c], RANG_SEL) for c in t1}}
    yc = {c: torch.full((len(sol[c]),), c, device=DEV, dtype=torch.long) for c in t1}
    pm, dist = {}, {}
    for v in VUES:
        pm[v], dist[v] = {}, {}
        for c in t1:
            with torch.no_grad(): notes = tete_cur(Fvue[v][c])
            pm[v][c] = pred_marge(notes, torch.arange(10, device=DEV), yc[c])
            Fn_v = F.normalize(Fvue[v][c], dim=1)
            dist[v][c] = (Fn_v - Fn_v.mean(0)).norm(dim=1)          # centre = moyenne de la classe dans la moitié sol
    vrai_mal = {c: pm["vraie"][c][0] != c for c in t1}
    vraie_marge = {c: pm["vraie"][c][1] for c in t1}

    # ---- Donnée 1 : qualité de V-c8mix (par classe, par tranche de marge) ----
    q = {"par_classe": {}, "par_tranche_marge": {}}
    for c in t1:
        est_mal, vm = pm["c8mix"][c][0] != c, vrai_mal[c]
        tp = int((est_mal & vm).sum())
        q["par_classe"][int(c)] = {
            "r2": r2(Fvue["c8mix"][c], F0s[c]),
            "cosinus": float(F.cosine_similarity(Fvue["c8mix"][c], F0s[c], dim=1).mean()),
            "accord_classe": float((pm["c8mix"][c][0] == pm["vraie"][c][0]).float().mean()),
            "precision_erreurs": tp / int(est_mal.sum()) if est_mal.any() else None,
            "rappel_erreurs": tp / int(vm.sum()) if vm.any() else None,
            "n_mal_estimees": int(est_mal.sum()), "n_mal_vraies": int(vm.sum()), "n": len(sol[c]),
            "accord_sous_mediane": float(((dist["c8mix"][c] <= dist["c8mix"][c].median()) ==
                                          (dist["vraie"][c] <= dist["vraie"][c].median())).float().mean())}
    Fe_all = torch.cat([Fvue["c8mix"][c] for c in t1]); F0_all = torch.cat([F0s[c] for c in t1])
    acc_all = torch.cat([(pm["c8mix"][c][0] == pm["vraie"][c][0]) for c in t1]).float()
    marg_all = torch.cat([vraie_marge[c] for c in t1])
    cos_all = F.cosine_similarity(Fe_all, F0_all, dim=1)
    bornes = torch.quantile(marg_all, torch.linspace(0, 1, 11, device=DEV))
    tranche = torch.bucketize(marg_all, bornes[1:-1])
    for d in range(10):
        s = tranche == d
        if s.any():
            q["par_tranche_marge"][d] = {"accord_classe": float(acc_all[s].mean()), "cosinus": float(cos_all[s].mean()),
                                         "marge_min": float(marg_all[s].min()), "n": int(s.sum())}
    q["global"] = {"r2": r2(Fe_all, F0_all), "cosinus": float(cos_all.mean()), "accord_classe": float(acc_all.mean())}
    r["vue"]["c8mix"] = q

    # ---- Donnée 2 : courbe rang / octets (carte mélangée) ----
    dim = Ft.shape[1]
    F1_all = torch.cat([F1s[c] for c in t1]); y_all = torch.cat([yc[c] for c in t1])
    vrai_pred_all = torch.cat([pm["vraie"][c][0] for c in t1]); vrai_mal_all = vrai_pred_all != y_all
    courbe = []
    for rg in RANGS:
        Fe = appliquer(carte, F1_all, rg)
        with torch.no_grad(): pe = tete_cur(Fe).argmax(1)
        est = pe != y_all
        courbe.append({"rang": rg, "octets": octets_carte(dim, rg), "r2": r2(Fe, F0_all),
                       "accord_classe": float((pe == vrai_pred_all).float().mean()),
                       "rappel_erreurs": float((est & vrai_mal_all).sum() / max(1, int(vrai_mal_all.sum()))),
                       "precision_erreurs": float((est & vrai_mal_all).sum() / max(1, int(est.sum())))})
    r["carte"]["courbe_rang"] = courbe

    # ---- Choix, portraits, réparations ----
    Fn0 = {c: F.normalize(F0s[c], dim=1) for c in t1}
    mu = {c: Fn0[c].mean(0) for c in t1}
    desc = octets_carte(dim, RANG_SEL) + 10 * (dim + 1) * 2
    for k in GRILLE_K:
        refs = []
        for j in range(N_REF):
            g = np.random.default_rng([80_000 + graine, k, j])
            refs.append(moyenne_portraits([portrait_classe(g.permutation(len(sol[c]))[:k].tolist(), Fn0[c], mu[c],
                                                           vrai_mal[c], vraie_marge[c]) for c in t1]))
        ref = {p: {"moyenne": float(np.mean([x[p] for x in refs])), "ecart_type": float(np.std([x[p] for x in refs])),
                   "valeurs": [x[p] for x in refs]} for p in PROPRIETES}
        r["portrait"][f"ref_k{k}"] = ref
        for ic, (regle, vue) in enumerate([("hasard", None)] + CONDITIONS):
            nom = f"hasard_k{k}" if vue is None else f"{regle}_{vue}_k{k}"
            g = np.random.default_rng([90_000 + graine, k, ic])
            pris, Fs, Ys, comp, ports = [], [], [], {}, []
            for c in t1:
                v_ = vue or "vraie"
                loc, nc = choisir5(regle, k, pm[v_][c][0], pm[v_][c][1], dist[v_][c], c, g)
                assert len(set(loc)) == len(loc) == k
                comp[int(c)] = nc
                ports.append(portrait_classe(loc, Fn0[c], mu[c], vrai_mal[c], vraie_marge[c]))
                lt = torch.tensor(loc, dtype=torch.long, device=DEV)
                pris.append(sol[c][loc]); Fs.append(F0s[c][lt]); Ys.append(torch.full((k,), c, device=DEV))
            pris = np.concatenate(pris)
            assert len(set(pris.tolist())) == len(pris) and not (set(pris.tolist()) & interdits)
            assert set(pris.tolist()) <= tout_sol
            r["cond"][nom], correct[nom] = ev(e1(torch.cat([Fb] + Fs), torch.cat([Yb] + Ys)))
            pm_ = moyenne_portraits(ports)
            r["portrait"][nom] = {"valeurs": pm_, "par_classe": ports,
                                  "z": {p: (pm_[p] - ref[p]["moyenne"]) / ref[p]["ecart_type"] if ref[p]["ecart_type"] > 0 else None
                                        for p in PROPRIETES}}
            r["choix"][nom] = [int(i) for i in pris]
            r["complements"][nom] = comp
            r["octets"][nom] = {"montants_jpeg": octets_jpeg(x_u8, pris),
                                "descendants": {None: 0, "c8mix": desc, "vraie": OCTETS_CORPS + 10 * (dim + 1) * 2}[vue],
                                "stockage_bord": OCTETS_CORPS if vue == "c8mix" else 0}

    for part in ("val", "test"):
        a1 = r["A1"][part]["anciennes"]; a0 = r["cond"]["C0"][part]["anciennes"]
        r[f"baisse_{part}"] = 100 * (a1 - a0)
        r[f"D_moins_C0_{part}"] = r["cond"]["D"][part]["anciennes"] - a0
        for v in r["cond"].values():
            v[part]["recuperation"] = juge_recuperation(v[part]["anciennes"], a0, a1 - a0) if a1 > a0 else None
        rD = r["cond"]["D"][part]["recuperation"]
        for v in r["cond"].values():
            rc = v[part]["recuperation"]
            v[part]["part_plafond"] = rc / rD if (rc is not None and rD and rD > 0.05) else None
    r["duree_min"] = (time.time() - t0) / 60
    return r, correct


# =========================== SYNTHÈSE ===========================
def verdict(nom, d):
    if d["moy"] is None: return f"{nom} NON CALCULABLE"
    lo, hi = d["ic95"]
    if lo > SEUIL: return f"{nom} TIENT (gain utile : borne basse > +3 points)"
    if hi < SEUIL:
        return f"{nom} PERDUE (un gain de 3 points est exclu)" + (" ; effet positif plus petit que 3 points" if lo > 0 else "")
    if lo > 0: return f"{nom} INDÉTERMINÉE pour le seuil de 3 points ; effet positif"
    return f"{nom} INDÉTERMINÉE"


def generalite(d_pool, moy_t1, moy_t2):
    """Critère écrit avant : borne basse > 0 sur les 10 passages des tirages 1 et 2 réunis, et moyenne > 0 sur chacun."""
    if d_pool["moy"] is None or moy_t1 is None or moy_t2 is None: return "GÉNÉRALITÉ NON CALCULABLE"
    if d_pool["ic95"][0] > 0 and moy_t1 > 0 and moy_t2 > 0: return "H9 GÉNÉRALE sur ce montage (tirages 1 et 2)"
    return "H9 vaut pour le tirage 0 seulement (généralité non montrée)"


def bootstrap_test(corrects, a, b, n=2000):
    g = np.random.default_rng(1); nt = len(corrects[0]["C0"]); vals = []
    for _ in range(n):
        s = g.integers(0, nt, nt); ds = []
        for cr in corrects:
            c0, dd = cr["C0"][s].mean(), cr["D"][s].mean()
            if dd - c0 <= 0: continue
            ds.append((cr[a][s].mean() - cr[b][s].mean()) / (dd - c0))
        if ds: vals.append(np.mean(ds))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]


def regression(lignes):
    """Gain sur le hasard ~ propriétés du portrait (centrées-réduites) + effets graine, tirage, budget, vue, règle."""
    if len(lignes) < 10: return None
    cols, noms = [], []
    for p in PROPRIETES:
        v = np.array([l["z"][p] if l["z"][p] is not None else 0.0 for l in lignes], float)
        cols.append((v - v.mean()) / (v.std() or 1)); noms.append(p)
    for cle in ("graine", "tirage", "k", "vue", "regle"):
        niveaux = sorted({str(l[cle]) for l in lignes})
        for nv in niveaux[1:]:
            cols.append(np.array([str(l[cle]) == nv for l in lignes], float)); noms.append(f"{cle}_{nv}")
    Xm = np.column_stack([np.ones(len(lignes))] + cols); yv = np.array([l["gain"] for l in lignes])
    coef, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    res = yv - Xm @ coef
    r2_ = 1 - (res ** 2).sum() / ((yv - yv.mean()) ** 2).sum() if yv.std() > 0 else None
    c = {n_: float(v) for n_, v in zip(noms, coef[1:]) if n_ in PROPRIETES}
    return {"coefficients_points_par_ecart_type": c, "r2": None if r2_ is None else float(r2_), "n": len(lignes),
            "prediction_ecrite_avant": {"atypicite_negative": c["distance_moyenne"] < 0,
                                        "mal_classees_positive": c["part_mal_classees"] > 0}}


def main():
    assert EMPREINTE_JUGE == EMPREINTE_ATTENDUE, f"juge modifié : {EMPREINTE_JUGE}"
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    x, y, noms, classes = charger_eurosat()
    ent, val, test = partager(y)
    hasard = np.random.default_rng(1).integers(0, 10, len(test))
    assert FAUX or 0.07 < juge_precision(hasard, y[test], range(10)) < 0.13
    assert juge_precision(y[test], y[test], range(10)) == 1.0
    h = lambda i: hashlib.md5(x[i].tobytes()).hexdigest()
    ht = {h(i) for i in test}
    assert not ({noms[i] for i in test} & {noms[i] for i in ent}) and not any(h(i) in ht for i in ent)
    X = ((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "faux": FAUX, "essai": ESSAI, "empreinte_juge": EMPREINTE_JUGE, "classes": classes, "runs": []}
    plan = list(PLAN_PASSAGES); n_total = len(plan)
    if ESSAI: plan = plan[:1]
    corrects = {}
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"=== Passage {n}/{len(plan)} : tirage {tirage}, graine {graine}", flush=True)
        r, cr = un_run(X, Y, y, x, ent, val, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r); corrects[(tirage, graine)] = cr
        print(f"  baisse test={r['baisse_test']:.1f} pts  D={100 * r['cond']['D']['test']['recuperation']:.1f} %  "
              f"D−C0={100 * r['D_moins_C0_test']:.1f} pts  R² c8mix={r['vue']['c8mix']['global']['r2']:.3f}  "
              f"durée={r['duree_min']:.1f} min", flush=True)
        if n == 1:
            estime = r["duree_min"] * n_total
            print(f"  ESSAI CHRONOMÉTRÉ : {r['duree_min']:.1f} min par passage, ~{estime:.0f} min pour {n_total} passages",
                  flush=True)
            if estime > PLAFOND_MIN and not FAUX:
                res["arret"] = f"estimation {estime:.0f} min > plafond {PLAFOND_MIN} min : arrêt après le passage 1"
                print("  ARRÊT :", res["arret"], flush=True); break

    alertes = ["ESSAI : un seul passage, ne pas conclure"] if ESSAI or "arret" in res else []
    exclus = [(r["tirage"], r["graine"]) for r in res["runs"] if r["D_moins_C0_test"] < D_MOINS_C0_MIN or r["baisse_test"] < 15]
    if exclus: alertes.append(f"passages exclus (D − C0 < {100 * D_MOINS_C0_MIN:.0f} pts ou baisse < 15) : {exclus}")
    gardes = [r for r in res["runs"] if (r["tirage"], r["graine"]) not in exclus]
    princ = [r for r in gardes if r["tirage"] == 0]
    t1r = [r for r in gardes if r["tirage"] == 1]; t2r = [r for r in gardes if r["tirage"] == 2]
    parts = lambda c, runs: [r["cond"][c]["test"]["part_plafond"] for r in runs]

    def ligne(c, runs):
        ps = parts(c, runs)
        if not ps or any(p is None for p in ps): return {"part": None, "ic95": [None, None]}
        m_, lo, hi = intervalle(ps); return {"part": m_, "ic95": [lo, hi]}

    def diff(a, b, runs):
        pa, pb = parts(a, runs), parts(b, runs)
        if not pa or any(p is None for p in pa + pb): return {"moy": None, "ic95": [None, None], "par_graine": None}
        d = [x_ - y_ for x_, y_ in zip(pa, pb)]
        m_, lo, hi = intervalle(d)
        brut = [100 * (r["cond"][a]["test"]["anciennes"] - r["cond"][b]["test"]["anciennes"]) for r in runs]
        return {"moy": m_, "ic95": [lo, hi], "par_graine": d, "points_bruts_moyens": float(np.mean(brut))}

    noms_cond = [c for c in res["runs"][0]["cond"] if c not in ("C0", "D")]
    table = {}
    for c in noms_cond:
        t_ = ligne(c, princ)
        if "_k" in c and not c.startswith("hasard"):
            k = int(c.rsplit("_k", 1)[1]); t_["diff_hasard"] = diff(c, f"hasard_k{k}", princ)
        if princ and c in princ[0]["octets"]:
            t_["octets"] = {"montants_jpeg": float(np.mean([r["octets"][c]["montants_jpeg"] for r in princ])),
                            "descendants": princ[0]["octets"][c]["descendants"],
                            "stockage_bord": princ[0]["octets"][c]["stockage_bord"]}
            t_["portrait_z"] = {p: (lambda v: None if not v else float(np.mean(v)))(
                [r["portrait"][c]["z"][p] for r in princ if r["portrait"][c]["z"][p] is not None]) for p in PROPRIETES}
            t_["complements_moyens"] = float(np.mean([sum(r["complements"][c].values()) for r in princ]))
        table[c] = t_

    kd = K_DECIDE
    A, B = f"typerr_c8mix_k{kd}", f"hasard_k{kd}"
    h9 = diff(A, B, princ)
    h9["ic95_images_du_test"] = bootstrap_test([corrects[(0, r["graine"])] for r in princ], A, B) if princ else [None, None]
    gen = {"tirage1": diff(A, B, t1r), "tirage2": diff(A, B, t2r), "tirages_1_et_2": diff(A, B, t1r + t2r)}
    verdicts = {"H9": verdict("H9", h9),
                "generalite": generalite(gen["tirages_1_et_2"], gen["tirage1"]["moy"], gen["tirage2"]["moy"])}
    explo = {}
    for k in GRILLE_K:
        explo[f"k{k}"] = {
            "H9_borne_vraie": diff(f"typerr_vraie_k{k}", f"hasard_k{k}", princ),
            "filtre_typique (typerr − erreurs, c8mix)": diff(f"typerr_c8mix_k{k}", f"erreurs_c8mix_k{k}", princ),
            "viser_erreurs (typerr − typ, c8mix)": diff(f"typerr_c8mix_k{k}", f"typ_c8mix_k{k}", princ),
            "viser_erreurs (typerr − typ, vraie)": diff(f"typerr_vraie_k{k}", f"typ_vraie_k{k}", princ),
            "dose_effet_c8mix": {f"q{qq}": diff(f"sansfacile{qq}_c8mix_k{k}", f"hasard_k{k}", princ) for qq in QS},
            "H9_k45_et_tirages": {"tirage1": diff(f"typerr_c8mix_k{k}", f"hasard_k{k}", t1r),
                                  "tirage2": diff(f"typerr_c8mix_k{k}", f"hasard_k{k}", t2r)}}

    qualite = {m_: float(np.mean([r["vue"]["c8mix"]["global"][m_] for r in princ])) for m_ in ("r2", "cosinus", "accord_classe")} if princ else {}
    for m_ in ("precision_erreurs", "rappel_erreurs", "accord_sous_mediane"):
        xs = [pc[m_] for r in princ for pc in r["vue"]["c8mix"]["par_classe"].values() if pc[m_] is not None]
        qualite[m_] = float(np.mean(xs)) if xs else None
    courbe = [{"rang": e["rang"], "octets": e["octets"],
               **{m_: float(np.mean([r["carte"]["courbe_rang"][i][m_] for r in princ]))
                  for m_ in ("r2", "accord_classe", "rappel_erreurs", "precision_erreurs")}}
              for i, e in enumerate(princ[0]["carte"]["courbe_rang"])] if princ else []

    lignes = []
    for r in gardes:
        for k in GRILLE_K:
            base = r["cond"][f"hasard_k{k}"]["test"]["part_plafond"]
            for regle, vue in CONDITIONS:
                c = f"{regle}_{vue}_k{k}"; pp = r["cond"][c]["test"]["part_plafond"]
                if pp is None or base is None: continue
                lignes.append({"graine": r["graine"], "tirage": r["tirage"], "k": k, "vue": vue, "regle": regle,
                               "gain": 100 * (pp - base), "z": r["portrait"][c]["z"]})
    transversale = {"regression": regression(lignes)}

    if princ:
        mD = float(np.mean([r["cond"]["D"]["test"]["recuperation"] for r in princ]))
        if abs(mD - D_REF) > D_TOL: alertes.append(f"D = {100 * mD:.1f} %, à plus de 7 points de 87 % : ne pas conclure")
    else:
        mD = None
    res.update({"table": table, "H9": h9, "generalisation": gen, "verdicts": verdicts, "exploratoire": explo,
                "qualite_c8mix": qualite, "courbe_carte": courbe, "transversale": transversale, "alertes": alertes,
                "exclus": exclus, "D_moyen": mD,
                "D_moins_C0": [round(100 * r["D_moins_C0_test"], 1) for r in res["runs"]]})
    with open(os.path.join(SORTIE, "p12_phase5.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, default=lambda o: None)

    pc = lambda v: "  —  " if v is None else f"{100 * v:5.1f}"
    print(f"\n================ PHASE 5 — SYNTHÈSE (test, tirage 0, {len(princ)} graines) ================")
    print(f"k0 (banque seule) : {pc(table['k0']['part'])}")
    for k in GRILLE_K:
        print(f"--- k = {k} ---  hasard part={pc(table[f'hasard_k{k}']['part'])}")
        for regle, vue in CONDITIONS:
            t_ = table[f"{regle}_{vue}_k{k}"]; d_ = t_["diff_hasard"]
            print(f"  {regle:13s} {vue:6s} part={pc(t_['part'])}  vs hasard={pc(d_['moy'])} "
                  f"[{pc(d_['ic95'][0])};{pc(d_['ic95'][1])}]  compl.={t_['complements_moyens']:.1f}  z(dist,mal,marge,div)="
                  + ",".join("—" if t_["portrait_z"][p] is None else f"{t_['portrait_z'][p]:.1f}" for p in PROPRIETES))
    print(f"H9 : {pc(h9['moy'])} [{pc(h9['ic95'][0])};{pc(h9['ic95'][1])}]  (images du test : "
          f"[{pc(h9['ic95_images_du_test'][0])};{pc(h9['ic95_images_du_test'][1])}])")
    for nom, d_ in gen.items(): print(f"  généralisation {nom} : {pc(d_['moy'])} [{pc(d_['ic95'][0])};{pc(d_['ic95'][1])}]")
    for v_ in verdicts.values(): print(v_)
    print("Qualité c8mix :", json.dumps(qualite, ensure_ascii=False))
    print("Courbe carte :", [(e["rang"], e["octets"], round(e["r2"], 3), round(e["rappel_erreurs"], 3)) for e in courbe])
    print("Transversale :", json.dumps(transversale["regression"], ensure_ascii=False))
    print("D − C0 (points) :", res["D_moins_C0"])
    print("ALERTES :", alertes or "aucune")


if __name__ == "__main__":
    main()
