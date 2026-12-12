# Projet 12 — Phase 0 — ESSAI COURT (10/12/2026)
# Plan : « Projet 12 — Apprendre sans oublier, état de l'art », section « Phase 0 — plan complet v2 ».
#
# But de l'essai court (5 à 10 % du budget). On ne conclut rien ici. On vérifie que tout marche :
#   1. Le juge : le hasard donne ~10 %, les vraies étiquettes donnent 100 %, aucune image commune
#      entre le test et l'entraînement ou la banque.
#   2. La perte de départ est proche de ln(10) ≈ 2,3.
#   3. Le modèle apprend par cœur 100 images (sinon le code d'entraînement est cassé).
#   4. La durée réelle d'une époque sur T4, pour recalculer le budget des 5 graines.
#   5. Une passe C0 (tâche 1, puis tâche 2 sans rien) mesurée sur la VALIDATION.
#      Si la baisse fait moins de 15 points, le montage n'oublie pas assez : on change la suite de tâches.
# Le TEST n'est jamais regardé ici. Il est gardé pour le rapport final.
#
# Sur Kaggle : accélérateur GPU T4, Internet activé (pour EuroSAT et les poids ImageNet).
# Si le téléchargement d'EuroSAT échoue, ajouter un jeu de données Kaggle « EuroSAT » (dossiers
# AnnualCrop, Forest, ...) en entrée : le script le trouve seul sous /kaggle/input.
#
# Test local sans GPU ni téléchargement : python3 projet12_p0_essai_court.py --faux

import hashlib, inspect, json, math, os, random, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FAUX = "--faux" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SORTIE = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("p12_sortie")
os.makedirs(SORTIE, exist_ok=True)

GRAINE_PARTAGE = 0          # partage et tirage des classes : fixes pour toute la phase 0
LOT, TAUX, MOMENTUM, EPOQUES = 128, 0.01, 0.9, 5
if FAUX:
    EPOQUES = 1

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


def charger_eurosat():
    """Renvoie (images uint8 N×64×64×3, étiquettes, noms de fichiers, noms de classes)."""
    if FAUX:
        rng = np.random.default_rng(0)
        n = 1000
        y = np.repeat(np.arange(10), n // 10)
        # images fausses mais apprenables : la couleur dépend un peu de la classe
        x = rng.integers(0, 200, (n, 64, 64, 3), dtype=np.uint8)
        x[..., 0] = np.clip(x[..., 0].astype(int) // 4 + y[:, None, None] * 20, 0, 255)
        return x, y, [f"faux_{i}.jpg" for i in range(n)], [f"classe{i}" for i in range(10)]
    from PIL import Image
    racine = None
    try:
        from torchvision.datasets import EuroSAT
        ds = EuroSAT(root=os.path.join(SORTIE, "donnees"), download=True)
        racine = ds.root
    except Exception as e:
        print("Téléchargement torchvision impossible :", repr(e)[:200])
    if racine is None or not os.path.isdir(racine):
        for base, dossiers, _ in os.walk("/kaggle/input"):
            if "AnnualCrop" in dossiers and "Forest" in dossiers:
                racine = base; break
    if racine is None:
        raise SystemExit("EuroSAT introuvable : activer Internet ou ajouter le jeu de données en entrée.")
    # torchvision met les dossiers de classes dans .../2750 ; on cherche le dossier qui les contient
    for base, dossiers, _ in os.walk(racine):
        if "AnnualCrop" in dossiers:
            racine = base; break
    classes = sorted(d for d in os.listdir(racine) if os.path.isdir(os.path.join(racine, d)))
    assert len(classes) == 10, classes
    X, Y, noms = [], [], []
    for c, nom_c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(racine, nom_c))):
            im = Image.open(os.path.join(racine, nom_c, f)).convert("RGB")
            assert im.size == (64, 64), (f, im.size)
            X.append(np.asarray(im)); Y.append(c); noms.append(f"{nom_c}/{f}")
    return np.stack(X), np.array(Y), noms, classes


def partager(y):
    """70 / 10 / 20 par classe, graine fixe."""
    rng = np.random.default_rng(GRAINE_PARTAGE)
    ent, val, test = [], [], []
    for c in range(10):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx); a, b = int(0.7 * n), int(0.8 * n)
        ent += idx[:a].tolist(); val += idx[a:b].tolist(); test += idx[b:].tolist()
    return np.array(ent), np.array(val), np.array(test)


MOY = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
ECART = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def en_tenseur(x_uint8):
    t = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).float() / 255.0
    return (t - MOY) / ECART


def nouveau_modele():
    from torchvision.models import resnet18, ResNet18_Weights
    poids = None if FAUX else ResNet18_Weights.IMAGENET1K_V1
    m = resnet18(weights=poids)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(DEV)


@torch.no_grad()
def predire(m, X):
    m.eval(); sorties = []
    for i in range(0, len(X), 512):
        sorties.append(m(X[i:i + 512].to(DEV)).argmax(1).cpu())
    return torch.cat(sorties).numpy()


def entrainer(m, X, Y, epoques, graine, journal=None):
    """Entraînement complet du modèle (BatchNorm en mode entraînement). Renvoie la durée par époque."""
    g = torch.Generator().manual_seed(graine)
    opt = torch.optim.SGD(m.parameters(), lr=TAUX, momentum=MOMENTUM)
    durees = []
    for ep in range(epoques):
        m.train(); t0 = time.time(); perte_tot, n = 0.0, 0
        ordre = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), LOT):
            j = ordre[i:i + LOT]
            xb, yb = X[j].to(DEV, non_blocking=True), Y[j].to(DEV)
            perte = F.cross_entropy(m(xb), yb)
            opt.zero_grad(); perte.backward(); opt.step()
            perte_tot += perte.item() * len(j); n += len(j)
        if DEV == "cuda": torch.cuda.synchronize()
        durees.append(time.time() - t0)
        if journal is not None:
            journal.append({"epoque": ep + 1, "perte": perte_tot / n, "duree_s": durees[-1]})
        print(f"  époque {ep + 1}/{epoques} perte={perte_tot / n:.3f} durée={durees[-1]:.1f}s")
    return durees


def main():
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "appareil": DEV, "faux": FAUX,
           "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None,
           "empreinte_juge": EMPREINTE_JUGE, "versions": {"torch": torch.__version__}}
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    x, y, noms, classes = charger_eurosat()
    print(f"{len(y)} images, classes : {classes}")
    res["n_images"] = int(len(y)); res["classes"] = classes
    ent, val, test = partager(y)

    rng = np.random.default_rng(GRAINE_PARTAGE)
    t1 = sorted(rng.choice(10, 5, replace=False).tolist()); t2 = [c for c in range(10) if c not in t1]
    banque = []
    for c in t1:
        idx_c = [i for i in ent if y[i] == c]
        banque += rng.choice(idx_c, 5, replace=False).tolist()
    res["taches"] = {"t1": [classes[c] for c in t1], "t2": [classes[c] for c in t2]}
    with open(os.path.join(SORTIE, "p12_partage.json"), "w") as f:
        json.dump({"entrainement": [noms[i] for i in ent], "validation": [noms[i] for i in val],
                   "test": [noms[i] for i in test], "banque_5": [noms[i] for i in banque],
                   "t1": t1, "t2": t2, "classes": classes}, f)

    # ---------- 1. Test du juge ----------
    yt = y[test]
    hasard = np.random.default_rng(1).integers(0, 10, len(yt))
    p_hasard = juge_precision(hasard, yt, t1)
    p_vrai = juge_precision(yt, yt, t1)
    noms_test = {noms[i] for i in test}
    fuite_noms = len(noms_test & {noms[i] for i in ent}) + len(noms_test & {noms[i] for i in banque})
    h = lambda i: hashlib.md5(x[i].tobytes()).hexdigest()
    h_test = {h(i) for i in test}
    fuite_pixels = sum(h(i) in h_test for i in ent)   # doublons exacts entre entraînement et test
    res["juge"] = {"hasard_anciennes": p_hasard, "vraies_etiquettes": p_vrai,
                   "fuite_noms": fuite_noms, "doublons_pixels_ent_test": int(fuite_pixels)}
    print("Juge :", res["juge"])
    juge_ok = 0.07 < p_hasard < 0.13 and p_vrai == 1.0 and fuite_noms == 0
    res["juge"]["ok"] = bool(juge_ok)

    X = en_tenseur(x); Y = torch.from_numpy(y).long()

    # ---------- 2 et 3. Perte de départ, puis apprendre par cœur 100 images ----------
    m = nouveau_modele()
    idx100 = torch.from_numpy(np.random.default_rng(2).choice(ent, 100, replace=False))
    xb, yb = X[idx100].to(DEV), Y[idx100].to(DEV)
    m.eval()
    with torch.no_grad():
        perte0 = F.cross_entropy(m(xb), yb).item()
    opt = torch.optim.SGD(m.parameters(), lr=TAUX, momentum=MOMENTUM)
    pas_100 = None
    for pas in range(1, 301):
        m.train(); perte = F.cross_entropy(m(xb), yb)
        opt.zero_grad(); perte.backward(); opt.step()
        if pas % 10 == 0:
            m.eval()
            with torch.no_grad():
                acc = (m(xb).argmax(1) == yb).float().mean().item()
            if acc == 1.0:
                pas_100 = pas; break
    res["perte_depart"] = perte0; res["ln10"] = math.log(10)
    res["par_coeur_100_images_pas"] = pas_100
    print(f"Perte de départ {perte0:.3f} (attendu ≈ 2,3) ; 100 images apprises par cœur en {pas_100} pas")
    del m

    # ---------- 4 et 5. Une passe C0, mesurée sur la validation ----------
    ent1 = torch.from_numpy(np.array([i for i in ent if y[i] in t1]))
    ent2 = torch.from_numpy(np.array([i for i in ent if y[i] in t2]))
    Xv, yv = X[val], y[val]
    m = nouveau_modele()
    jt1, jt2 = [], []
    print("Tâche 1 :")
    d1 = entrainer(m, X[ent1], Y[ent1], EPOQUES, graine=100, journal=jt1)
    pv = predire(m, Xv)
    a1 = juge_precision(pv, yv, t1)
    print("Tâche 2 (C0, sans rien) :")
    d2 = entrainer(m, X[ent2], Y[ent2], EPOQUES, graine=101, journal=jt2)
    pv = predire(m, Xv)
    a2_c0 = juge_precision(pv, yv, t1)
    nouv = juge_precision(pv, yv, t2); tout = juge_precision(pv, yv, range(10))
    baisse = a1 - a2_c0
    res["c0_validation"] = {"A1": a1, "A2_C0": a2_c0, "baisse_points": 100 * baisse,
                            "nouvelles_classes": nouv, "10_classes": tout,
                            "courbe_t1": jt1, "courbe_t2": jt2}
    res["montage_valide"] = bool(100 * baisse >= 15)

    # ---------- Budget recalculé ----------
    duree_ep = float(np.mean(d1 + d2))   # une époque sur ~9 450 images (une tâche)
    # par graine : t1 + t2 de C0 et C2 (C2 réutilise t1), C1/C1b/C3 (petits), D, R (10 classes, ×2 images)
    epoques_par_graine = EPOQUES * (1 + 2 + 2) + 5
    res["budget"] = {"duree_epoque_s": duree_ep,
                     "estime_par_graine_min": duree_ep * epoques_par_graine / 60,
                     "estime_5_graines_plus_2_tirages_h": duree_ep * epoques_par_graine * 7 / 3600}

    print("\n================ RÉSUMÉ ================")
    print(json.dumps({k: v for k, v in res.items() if k != "c0_validation"}, indent=1, ensure_ascii=False))
    print("C0 (validation) :", {k: round(v, 4) for k, v in res["c0_validation"].items() if not k.startswith("courbe")})
    print("Juge OK :", juge_ok, "| Montage valide (baisse ≥ 15 pts) :", res["montage_valide"])
    with open(os.path.join(SORTIE, "p12_essai_court.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("Résultat écrit dans", os.path.join(SORTIE, "p12_essai_court.json"))


if __name__ == "__main__":
    main()
