# Projet 12 — Phase 3 — auto-étiquetage à bord et compression des images (12/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 3 — plan v2 » (critiqué par GPT,
# feu vert d'Axel le 12/12/2026). Bilan d'avant : « Projet 12 — Bilan des phases 0 à 2 ».
# Même montage, mêmes graines, mêmes banques, même juge (b7a44157d180527d) que les phases 1 et 2.
#   Axe A (zéro octet) : le satellite classe un réservoir R d'images NON étiquetées (10 classes), garde les plus sûres
#     pour chaque ancienne classe, et refait E1 avec. Pseudo-étiquetage inspiré de Lee 2013 et FixMatch (Sohn et al.
#     2020) ; ce n'est pas FixMatch (pas de cohérence). Grille de 8 réglages, choix sur la validation.
#   Axe B : images au hasard envoyées en JPEG q90 / q50 / q25 (64 px) et q50 en 32 px agrandie à bord.
#   Variante exploratoire : auto-étiquetage + k images reçues, contre les mêmes k images seules (mêmes octets).
# H4 : A − E1 ≥ +10 points (borne basse). H5 : q25 − q90 à k = 45 > −3 points, octets ÷ ≥ 2.
# Kaggle : GPU T4, Internet activé. Test local : python3 projet12_p3.py --faux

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
BANQUE = 5                      # images par ancienne classe, déjà à bord
TAILLES_R = [5000, 1000]        # réservoir non étiqueté : 5 000 = condition principale, 1 000 = secondaire
REGLES = ["top", "seuil"]       # les M plus sûres ; ou probabilité ≥ SEUIL, au plus M
SEUIL = 0.9
GRILLE_M = [20, 100]
GRILLE_TOURS = [1, 2]
K_B = [5, 15, 45, 135]          # images reçues par ancienne classe (axe B)
FORMATS = {"q90": (90, 64), "q50": (50, 64), "q25": (25, 64), "q50_32px": (50, 32)}
K_VARIANTE = [5, 15]
GRILLE_E1 = [(p, lr) for p in (200, 1000) for lr in (0.01, 0.1)]
E1_FIXE = (200, 0.01)           # tête de départ et tête intermédiaire (tour 2) : réglage des phases 0b à 2
PAR_CLASSE_E1 = 12
SEUIL_H4, SEUIL_H5, RATIO_H5, K_H5 = 0.10, -0.03, 2.0, 45
D_REF, D_TOL = 0.870, 0.07
if FAUX:
    EPOQUES, EPOQUES_SONDE, GRAINES, TIRAGES_EN_PLUS = 1, 2, [0, 1], [1]
    TAILLES_R, GRILLE_M, K_B, K_VARIANTE, K_H5 = [200, 80], [5, 20], [2, 5, 10], [2, 5], 5
    GRILLE_E1 = [(p, lr) for p in (20, 50) for lr in (0.01, 0.1)]
    E1_FIXE = (20, 0.01)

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


# =========================== OUTILS DE LA PHASE 3 ===========================
def selectionner(tete, FR, t1, regle, M):
    """Pour chaque ancienne classe c : images de R rangées dans c par la tête, les plus sûres d'abord
    (départage : indice le plus petit), au plus M. Règle « seuil » : seulement si probabilité ≥ SEUIL."""
    with torch.no_grad():
        p = F.softmax(tete(FR), dim=1); conf, pred = p.max(1)
    idx, lab = [], []
    for c in t1:
        cand = torch.nonzero(pred == c).flatten()
        if regle == "seuil": cand = cand[conf[cand] >= SEUIL]
        if len(cand):
            ordre = torch.sort(-conf[cand], stable=True).indices
            cand = cand[ordre][:M]
        idx.append(cand); lab.append(torch.full((len(cand),), c, device=FR.device, dtype=torch.long))
    return torch.cat(idx), torch.cat(lab)


def diag_pseudo(idx, lab, yR, t1):
    """Diagnostic seulement (vraies étiquettes cachées) : par classe, gardées, justes, vraies classes d'origine."""
    out = {}
    for c in t1:
        vrai = yR[idx[lab == c]]
        out[str(c)] = {"gardees": int(len(vrai)), "justes": int((vrai == c).sum()),
                       "vraies": [int((vrai == j).sum()) for j in range(10)]}
    return out


def compresser(x_u8, indices, qualite, taille):
    """JPEG (PIL, réglages par défaut sauf la qualité). Si taille < 64 : réduite avant, agrandie à bord (bilinéaire).
    Renvoie les images décodées (uint8) et les octets de chaque image (+ 1 octet d'étiquette)."""
    from PIL import Image
    imgs, octets = [], []
    for i in indices:
        im = Image.fromarray(x_u8[i])
        if taille != 64: im = im.resize((taille, taille), Image.BILINEAR)
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=qualite)
        octets.append(len(buf.getvalue()) + 1)
        d = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        if taille != 64: d = d.resize((64, 64), Image.BILINEAR)
        imgs.append(np.asarray(d))
    return np.stack(imgs), octets


def vers_X(arr):
    return ((torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0 - MOY) / ECART).to(DEV)


CONFIGS = [(rg, M, t) for rg in REGLES for M in GRILLE_M for t in GRILLE_TOURS]


# =========================== UN PASSAGE ===========================
def un_run(X, Y, y_np, x_u8, ent, val, test, t1, graine):
    t2 = [c for c in range(10) if c not in t1]
    yv, yt = y_np[val], y_np[test]
    Xv, Xt = X[torch.from_numpy(val).to(DEV)], X[torch.from_numpy(test).to(DEV)]
    rng = np.random.default_rng(10_000 + graine)          # mêmes banques qu'en phases 0 à 2
    ent1 = np.array([i for i in ent if y_np[i] in t1]); ent2 = np.array([i for i in ent if y_np[i] in t2])
    ordre = {c: rng.permutation([i for i in ent1 if y_np[i] == c]) for c in t1}
    banque = np.concatenate([ordre[c][:BANQUE] for c in t1])
    # Réservoir non étiqueté R : 10 classes, hors banque, tiré avant tout essai (graine à part)
    cand_R = np.array([i for i in ent if i not in set(banque.tolist())])
    R_tout = np.random.default_rng(20_000 + graine).permutation(cand_R)[:max(TAILLES_R)]
    setR = set(R_tout.tolist())
    envoyables = {c: np.array([i for i in ordre[c][BANQUE:] if i not in setR]) for c in t1}
    toutes_env = set(np.concatenate(list(envoyables.values())).tolist())
    assert not (setR & set(banque.tolist())) and not (setR & toutes_env) and not (toutes_env & set(banque.tolist()))
    assert not ((setR | toutes_env | set(banque.tolist())) & (set(val.tolist()) | set(test.tolist())))
    i1, i2 = torch.from_numpy(ent1).to(DEV), torch.from_numpy(ent2).to(DEV)
    t0 = time.time(); n_e1 = 0
    r = {"graine": graine, "t1": t1, "t2": t2, "cond": {}, "octets": {}, "pseudo": {}}

    m1 = nouveau_modele(graine); entrainer(m1, X[i1], Y[i1], EPOQUES, graine)
    r["A1"] = {"val": mesure(predire(m1, Xv), yv, t1, t2), "test": mesure(predire(m1, Xt), yt, t1, t2)}
    m0 = copy.deepcopy(m1); entrainer(m0, X[i2], Y[i2], EPOQUES, graine + 1)

    Fn, Fv, Ft = traits(m0, X[i2]), traits(m0, Xv), traits(m0, Xt)
    Yn = Y[i2]
    ev = lambda fn: evaluer(fn, Fv, yv, Ft, yt, t1, t2)
    def e1(Fa, Ya, pas, lr):
        nonlocal n_e1; n_e1 += 1
        return e1_equilibre(m0.fc, Fn, Yn, Fa, Ya, t1, t2, pas, lr, graine + 5)
    r["cond"]["C0"] = ev(m0.fc)
    ient = torch.from_numpy(ent).to(DEV)
    r["cond"]["D"] = ev(sonde(traits(m0, X[ient]), Y[ient], graine))
    ib = torch.from_numpy(banque).to(DEV); Fb, Yb = traits(m0, X[ib]), Y[ib]
    for pas, lr in GRILLE_E1:
        r["cond"][f"k0_E1_p{pas}_lr{lr}"] = ev(e1(Fb, Yb, pas, lr))

    iR = torch.from_numpy(R_tout).to(DEV); FR_tout, yR_tout = traits(m0, X[iR]), Y[iR]

    def auto_etiquetage(prefixe, Fbase, Ybase, FR, yR):
        """Tête de départ E1 (réglage fixe) sur la base ; sélection ; tour 2 : sélection refaite depuis zéro avec
        la tête du tour 1 (remplace la 1re) ; puis E1 avec la grille, sur base + images gardées."""
        tete0 = e1(Fbase, Ybase, *E1_FIXE)
        for regle, M, tours in CONFIGS:
            tete, diags = tete0, []
            for t in range(tours):
                idx, lab = selectionner(tete, FR, t1, regle, M)
                diags.append(diag_pseudo(idx, lab, yR, t1))
                if t < tours - 1:
                    tete = e1(torch.cat([Fbase, FR[idx]]), torch.cat([Ybase, lab]), *E1_FIXE)
            cfg = f"{prefixe}_{regle}_M{M}_t{tours}"
            r["pseudo"][cfg] = diags
            Fa, Ya = torch.cat([Fbase, FR[idx]]), torch.cat([Ybase, lab])
            for pas, lr in GRILLE_E1:
                r["cond"][f"{cfg}_E1_p{pas}_lr{lr}"] = ev(e1(Fa, Ya, pas, lr))

    # ---- Axe A : auto-étiquetage, zéro octet ----
    for N in TAILLES_R:
        auto_etiquetage(f"A_N{N}", Fb, Yb, FR_tout[:N], yR_tout[:N])

    # ---- Axe B : images au hasard, compressées ----
    kmax = max(K_B); Fq90 = {}
    for fmt, (q, taille) in FORMATS.items():
        Fk, Ok = {}, {}
        for c in t1:
            sel = envoyables[c][:kmax]
            arr, octs = compresser(x_u8, sel, q, taille)
            Fk[c] = traits(m0, vers_X(arr)); Ok[c] = octs
        if fmt == "q90": Fq90 = Fk
        for k in K_B:
            Fa = torch.cat([Fb] + [Fk[c][:k] for c in t1])
            Ya = torch.cat([Yb] + [torch.full((k,), c, device=DEV) for c in t1])
            for pas, lr in GRILLE_E1:
                r["cond"][f"B_{fmt}_k{k}_E1_p{pas}_lr{lr}"] = ev(e1(Fa, Ya, pas, lr))
            r["octets"][f"B_{fmt}_k{k}"] = int(sum(sum(Ok[c][:k]) for c in t1))

    # ---- Variante exploratoire : auto-étiquetage + k images reçues (q90), N principal ----
    N0 = TAILLES_R[0]
    for k in K_VARIANTE:
        Fbase = torch.cat([Fb] + [Fq90[c][:k] for c in t1])
        Ybase = torch.cat([Yb] + [torch.full((k,), c, device=DEV) for c in t1])
        auto_etiquetage(f"V_k{k}", Fbase, Ybase, FR_tout[:N0], yR_tout[:N0])

    for part in ("val", "test"):
        a1 = r["A1"][part]["anciennes"]; a0 = r["cond"]["C0"][part]["anciennes"]
        r[f"baisse_{part}"] = 100 * (a1 - a0)
        for v in r["cond"].values():
            v[part]["recuperation"] = juge_recuperation(v[part]["anciennes"], a0, a1 - a0) if a1 > a0 else None
        rD = r["cond"]["D"][part]["recuperation"]
        for v in r["cond"].values():
            rc = v[part]["recuperation"]
            v[part]["part_plafond"] = rc / rD if (rc is not None and rD and rD > 0.05) else None
    r["cout_bord"] = {"reglages_E1": n_e1, "images_classees_max": max(TAILLES_R) * max(GRILLE_TOURS)}
    r["duree_min"] = (time.time() - t0) / 60
    return r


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
           "faux": FAUX, "empreinte_juge": EMPREINTE_JUGE, "classes": classes, "runs": []}
    plan = [(0, g) for g in GRAINES] + [(t, 0) for t in TIRAGES_EN_PLUS]
    for n, (tirage, graine) in enumerate(plan, 1):
        t1 = tirage_classes(tirage)
        print(f"=== Run {n}/{len(plan)} : tirage {tirage}, graine {graine}", flush=True)
        r = un_run(X, Y, y, x, ent, val, test, t1, graine); r["tirage"] = tirage
        res["runs"].append(r)
        print(f"  baisse test={r['baisse_test']:.1f} pts  D={100 * r['cond']['D']['test']['recuperation']:.1f} %  "
              f"réglages E1={r['cout_bord']['reglages_E1']}  durée={r['duree_min']:.1f} min", flush=True)

    # ======================= SYNTHÈSE (tirage 0, 5 graines) =======================
    princ = [r for r in res["runs"] if r["tirage"] == 0]
    autres = [r for r in res["runs"] if r["tirage"] != 0]
    cles = list(princ[0]["cond"])
    def moy_val(k, runs=princ):
        v = [r["cond"][k]["val"]["recuperation"] for r in runs]
        return -1e9 if any(x_ is None for x_ in v) else float(np.mean(v))
    def parts(k, runs=princ): return [r["cond"][k]["test"]["part_plafond"] for r in runs]
    meilleur = lambda pref: max([c for c in cles if c.startswith(pref)], key=moy_val)
    choix = {"k0": meilleur("k0_E1_")}
    for N in TAILLES_R: choix[f"A_N{N}"] = meilleur(f"A_N{N}_")
    for fmt in FORMATS:
        for k in K_B: choix[f"B_{fmt}_k{k}"] = meilleur(f"B_{fmt}_k{k}_E1_")
    for k in K_VARIANTE: choix[f"V_k{k}"] = meilleur(f"V_k{k}_")

    def ligne(cle, runs=princ):
        ps = parts(cle, runs)
        if any(p is None for p in ps): return {"part": None, "ic95": [None, None], "par_graine": ps}
        m_, lo, hi = intervalle(ps)
        return {"part": m_, "ic95": [lo, hi], "par_graine": ps}

    def diff(c_a, c_b, runs=princ):
        pa, pb = parts(c_a, runs), parts(c_b, runs)
        if any(p is None for p in pa + pb): return {"moy": None, "ic95": [None, None], "par_graine": None}
        d = [a - b for a, b in zip(pa, pb)]; m_, lo, hi = intervalle(d)
        return {"moy": m_, "ic95": [lo, hi], "par_graine": d}

    table = {"k0": {**ligne(choix["k0"]), "choix": choix["k0"]}}
    for N in TAILLES_R:
        table[f"A_N{N}"] = {**ligne(choix[f"A_N{N}"]), "choix": choix[f"A_N{N}"],
                            "diff_E1": diff(choix[f"A_N{N}"], choix["k0"])}
    for fmt in FORMATS:
        for k in K_B:
            c = f"B_{fmt}_k{k}"
            table[c] = {**ligne(choix[c]), "choix": choix[c],
                        "octets": float(np.mean([r["octets"][c] for r in princ])),
                        "diff_q90": None if fmt == "q90" else diff(choix[c], choix[f"B_q90_k{k}"])}
    for k in K_VARIANTE:
        table[f"V_k{k}"] = {**ligne(choix[f"V_k{k}"]), "choix": choix[f"V_k{k}"],
                            "diff_memes_images": diff(choix[f"V_k{k}"], choix[f"B_q90_k{k}"])}

    # Équivalent hasard de A : interpolation linéaire en k sur la courbe q90 (k0 = 0 image reçue)
    ks = [0] + K_B; s0 = [table["k0"]["part"]] + [table[f"B_q90_k{k}"]["part"] for k in K_B]
    def equiv(p):
        if p is None or any(v is None for v in s0): return None
        if p <= s0[0]: return "≤ 0"
        for i in range(1, len(ks)):
            if s0[i] >= p and s0[i] > s0[i - 1]:
                return round(ks[i - 1] + (p - s0[i - 1]) / (s0[i] - s0[i - 1]) * (ks[i] - ks[i - 1]), 1)
        return f"≥ {ks[-1]}"
    for N in TAILLES_R: table[f"A_N{N}"]["equivalent_hasard"] = equiv(table[f"A_N{N}"]["part"])
    B90 = {fmt: next((table[f"B_{fmt}_k{k}"]["octets"] for k in K_B
                      if table[f"B_{fmt}_k{k}"]["ic95"][0] is not None and table[f"B_{fmt}_k{k}"]["ic95"][0] >= 0.90), None)
           for fmt in FORMATS}

    # ---- H4 ----
    d4 = table[f"A_N{TAILLES_R[0]}"]["diff_E1"]
    if d4["moy"] is None: h4 = "H4 NON CALCULABLE"
    elif d4["ic95"][0] > SEUIL_H4: h4 = "H4 TIENT : l'auto-étiquetage gagne plus de 10 points sur E1, à zéro octet"
    elif d4["ic95"][1] < SEUIL_H4: h4 = "H4 PERDUE" + (" (gain modeste mais réel : borne basse > 0)" if d4["ic95"][0] > 0 else "")
    else: h4 = "H4 INDÉTERMINÉE"
    # ---- H5 ----
    d5 = table[f"B_q25_k{K_H5}"]["diff_q90"]
    ratio = float(np.mean([r["octets"][f"B_q90_k{K_H5}"] / r["octets"][f"B_q25_k{K_H5}"] for r in princ]))
    if d5["moy"] is None: h5 = "H5 NON CALCULABLE"
    elif d5["ic95"][0] > SEUIL_H5 and ratio >= RATIO_H5: h5 = f"H5 TIENT : q25 perd moins de 3 points, octets ÷ {ratio:.2f}"
    elif d5["ic95"][1] < SEUIL_H5 or ratio < RATIO_H5: h5 = f"H5 PERDUE (octets ÷ {ratio:.2f})"
    else: h5 = f"H5 INDÉTERMINÉE (octets ÷ {ratio:.2f})"

    # ---- Diagnostics du pseudo-étiquetage (réglage choisi, dernier tour) ----
    diag = {}
    for N in TAILLES_R:
        cfg = choix[f"A_N{N}"].split("_E1_")[0]; par_run = []
        for r in princ:
            dd = r["pseudo"][cfg][-1]
            g_ = sum(v["gardees"] for v in dd.values()); j_ = sum(v["justes"] for v in dd.values())
            par_run.append({"gardees": g_, "justesse": (j_ / g_) if g_ else None,
                            "par_classe": {c: (v["gardees"], v["justes"]) for c, v in dd.items()}})
        diag[cfg] = par_run
    alertes = []
    if min(r["baisse_test"] for r in res["runs"]) < 15: alertes.append("INVALIDE : baisse < 15 points")
    mD = float(np.mean([r["cond"]["D"]["test"]["recuperation"] for r in princ]))
    if abs(mD - D_REF) > D_TOL: alertes.append(f"D = {100 * mD:.1f} %, à plus de 7 points de 87 % : ne pas conclure")
    def un(r, c_a, c_b):
        a, b = r["cond"][c_a]["test"]["part_plafond"], r["cond"][c_b]["test"]["part_plafond"]
        return None if a is None or b is None else a - b
    robust = {f"tirage{r['tirage']}": {"A_moins_E1": un(r, choix[f"A_N{TAILLES_R[0]}"], choix["k0"]),
                                       "q25_moins_q90": un(r, choix[f"B_q25_k{K_H5}"], choix[f"B_q90_k{K_H5}"])}
              for r in autres}
    res.update({"choix_reglages": choix, "table": table, "B90_octets": B90, "H4": h4, "H5": h5, "ratio_octets_H5": ratio,
                "diagnostic_pseudo": diag, "alertes": alertes, "robustesse": robust})
    with open(os.path.join(SORTIE, "p12_phase3.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False)

    pc = lambda v: "  —  " if v is None else f"{100 * v:5.1f}"
    iv = lambda e: f"{pc(e['ic95'][0])};{pc(e['ic95'][1])}"
    print("\n================ PHASE 3 — SYNTHÈSE (test, tirage 0, 5 graines) ================")
    print("Part du plafond D. IC95 par rééchantillonnage des valeurs par graine.")
    print(f"E1 (banque seule, zéro octet) : {pc(table['k0']['part'])} [{iv(table['k0'])}]  choix={table['k0']['choix']}")
    for N in TAILLES_R:
        t_ = table[f"A_N{N}"]; d_ = t_["diff_E1"]
        print(f"A auto-étiquetage N={N} : {pc(t_['part'])} [{iv(t_)}]  A−E1={pc(d_['moy'])} [{iv(d_)}]  "
              f"équiv. hasard={t_['equivalent_hasard']}  choix={t_['choix']}")
    for cfg, pr in diag.items():
        print(f"  pseudo {cfg} : gardées={[p['gardees'] for p in pr]}  justesse={[None if p['justesse'] is None else round(p['justesse'], 3) for p in pr]}")
    for k in K_B:
        print(f"--- B, k = {k} images par classe ---")
        for fmt in FORMATS:
            t_ = table[f"B_{fmt}_k{k}"]; d_ = t_["diff_q90"]
            print(f"  {fmt:9s} part={pc(t_['part'])} [{iv(t_)}]  octets={t_['octets']:.0f}" +
                  ("" if d_ is None else f"  −q90={pc(d_['moy'])} [{iv(d_)}]"))
    print("B90 (octets) :", B90)
    for k in K_VARIANTE:
        t_ = table[f"V_k{k}"]; d_ = t_["diff_memes_images"]
        print(f"Variante A + {k} images : {pc(t_['part'])} [{iv(t_)}]  − mêmes images seules={pc(d_['moy'])} [{iv(d_)}]")
    print(h4); print(h5)
    print("ALERTES :", alertes or "aucune")
    print("Robustesse (exploratoire) :", json.dumps(robust, ensure_ascii=False))
    print("\nJSON compact (archivage) :")
    compact = {k: res[k] for k in ("H4", "H5", "ratio_octets_H5", "B90_octets", "alertes", "robustesse", "table")}
    compact["runs"] = [{"tirage": r["tirage"], "graine": r["graine"], "baisse_test": round(r["baisse_test"], 2),
                        "D_test": round(r["cond"]["D"]["test"]["recuperation"], 4), "duree_min": round(r["duree_min"], 2)}
                       for r in res["runs"]]
    print(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
