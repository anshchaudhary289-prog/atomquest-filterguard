# FilterGuard — Subah Run Karne ki Guide (Ansh ke liye)

Ye guide tumhare laptop (ASUS X411UA, 8GB RAM) ko dhyaan me rakh kar
likhi hai. Dashboard chalana halka kaam hai. **Training chalana heavy
hai — wo laptop par mat chalana**, model pehle se trained rakha hai.

## Pehle ye samajh lo

- Project **synthetic (nakli/simulated) data** par hai — 200 virtual
  purifier units. Real purifier se koi connection nahi hai.
- Dashboard me jo charts dikhenge wo generated CSV ka playback hai,
  live sensor data nahi.
- Sab kuch D: drive par rakho, C: par nahi (C: par 25–30GB free rakhna hai).

## Step 1 — Code laptop par lao

GitHub se latest code lo (ya jo folder tumhare paas hai wahi use karo):

```powershell
cd D:\
git clone https://github.com/anshchaudhary289-prog/atomquest-filterguard.git
cd atomquest-filterguard
```

Agar folder pehle se hai to usi me `git pull` kar lo. Dhyaan rahe:
round-2 ke changes jab tak GitHub par push nahi hote, clone me purana
(round-1) version milega — wo bhi bilkul sahi chalta hai.

## Step 2 — Python check karo

```powershell
python --version
```

Python 3.11 ya usse upar hona chahiye. Agar `python` command na mile
to `py --version` try karo, aur aage ke commands me `python` ki jagah
`py` use karo.

## Step 3 — Virtual environment banao (ek hi baar)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Agar PowerShell activation par error de ("running scripts is
disabled"), to ye chalao aur phir dobara activate karo:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Activate hone par prompt ke aage `(venv)` dikhega.

## Step 4 — Packages install karo

```powershell
pip install -r requirements.txt
```

Ye ~200–300MB download karega aur kuch minute lega. Sirf pehli baar
karna hai. Test chalane hon to ye bhi:

```powershell
pip install -r requirements-dev.txt
```

## Step 5 — Pehle health check (sabse zaroori)

```powershell
python health_check.py
```

**Sahi output aisa dikhna chahiye:**

```
============================================================
AtomQuest FilterGuard — Health Check
============================================================
OK: Synthetic data CSV found at ...
OK: Trained model pickle found at ...
OK: Training metrics JSON found at ...
OK: Data loadable — 30335 rows, 200 units
OK: Model loadable — ...
OK: Model predicts — unit 1 day ...: P(fail)=..., class=...
OK: Metrics loadable — accuracy=..., recall=..., FNR=...
============================================================
All checks passed. Project is ready to run.
```

Agar "All checks passed" aa gaya to samjho sab ready hai.

## Step 6 — Dashboard chalao

```powershell
streamlit run app/dashboard.py
```

- Browser khud khul jayega `http://localhost:8501` par.
- Pehli baar load hone me 10–30 second lag sakte hain (purana laptop
  hai, ghabrana mat). Chrome ke extra tabs band rakhna, RAM bachegi.
- Left sidebar se unit select karo, "Today (day)" slider ghumao,
  Next/Prev dabao, ya "Simulate forward (auto)" chalao.
- Jab probability threshold (25%/30% — jo version chal raha hai uske
  hisaab se) se upar jayegi to laal alert aur fail-safe panel dikhega.
- Band karne ke liye terminal me `Ctrl+C` dabao.

## Step 7 — Tests chalao (optional, halka hai)

```powershell
pytest tests/ -q
```

Sahi output: saare tests `passed` (round-1 me 48, round-2 ke baad
isse zyada). Ye 1 minute se kam me ho jata hai.

## Ye laptop par MAT chalana

| Command | Kyun nahi |
|---|---|
| `python model/train_model.py` | Poori training + experiments + CV — laptop par bahut slow, RAM bhi khayega. Model pehle se trained hai, zaroorat nahi. |
| `python data/generate_synthetic_data.py` | Data dobara ban jayega; chal to jayega lekin zaroorat nahi, CSV pehle se hai. Galti se chala bhi diya to seed fixed (42) hai, wahi data banega, kuch bigdega nahi. |

## Agar error aaye to

| Error | Matlab / ilaaj |
|---|---|
| `python is not recognized` | Python install nahi hai ya PATH me nahi. `py` try karo; na mile to python.org se install karke "Add to PATH" tick karo. |
| `ModuleNotFoundError: No module named 'streamlit'` (ya pandas/sklearn) | venv activate nahi hai, ya Step 4 nahi hua. `(venv)` prompt check karo, phir `pip install -r requirements.txt`. |
| `running scripts is disabled` | Step 3 wala `Set-ExecutionPolicy` command chalao. |
| Port 8501 busy / page nahi khula | Dusra port use karo: `streamlit run app/dashboard.py --server.port 8502` |
| Dashboard bahut slow hai | Chrome tabs band karo, playback speed "Slow" rakho, slider ek-ek karke badhao. Pehla load hi sabse slow hota hai. |
| Health check me FAIL | Jo file missing bataye, wo GitHub se dobara lo (`git pull` ya fresh clone). Model file `model/filterguard_model.pkl` aur data `data/synthetic_filter_data.csv` hona hi chahiye. |
| Kuch bhi samajh na aaye | Error ka screenshot/text Muse ko bhej do, wahi se aage badhenge. Khud files delete mat karna. |

## Wapas purane version par jana ho to

GitHub par purana working version commit `75539f0` (round-1 se pehle)
aur `489550e` (round-1) par hamesha maujood hai. Kuch toote to Muse ko
bolo, ek step me wapas le jayenge — khud experiment mat karna.
