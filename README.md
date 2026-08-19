# Backgammon Analyzer v2

This version removes `gnubg-nn`, which was the dependency causing Streamlit Cloud deployment to fail under Python 3.14.

## Board convention
- Top row: 12 ... 1 (left to right)
- Bottom row: 13 ... 24 (left to right)
- White moves 24 -> 1
- Black moves 1 -> 24
- The bar is tracked separately because it changes legal move generation.

## Deploy
Upload/replace these files in the repository:
- `app.py`
- `requirements.txt`
- `.streamlit/config.toml`

Then redeploy the Streamlit app.

## Important
The app currently asks for the two dice manually. The screenshot parser reconstructs the 24 board points. The move engine is a pure-Python legal-move generator plus a tactical evaluation/search layer, so it does not depend on `gnubg-nn`.
