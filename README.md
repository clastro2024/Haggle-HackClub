# Haggle HackClub Models (by Clastron)

This is my try with the [Haggle Competition by HackClub](https://haggle.hackclub.com/)

**Currently:** _Week 2_

~~**Note:** This is my first ever actual HackClub competition participation and using Hackatime and also really wanted to get a submission as fast as possible, so the code and structuring are not really the highest quality right now :/ Soooo, please better not "haggle" over this~~  
Don't worry for now.... :)

## Repository

- `predict.py` - Main Entrypoint for Ship
- `/archives` - n0t 10st medi4 f0r sure
- <details>
    <summary><code>/Week 1</code> - Week 1 Files:</summary> 
    <ul>
      <li> <code>/Week 1/main.ipynb</code> - <strike>Main full organized pipeline</strike> ig not for this week </li>
      <li> <code>/Week 1/proto.ipynb</code> - Just prototyping and slacking code </li>
      <li> <code>/Week 1/train.csv</code> - Train Data File </li>
      <li> <code>/Week 1/predict.py</code> - Final Code submitted for prediction </li>
      <li> <code>/Week 1/ensemble.pkl</code> - Final Saved Model </li>
    </ul>
  </details>

- <details open>
    <summary><code>/Week 2</code> - Week 2 "Files".... ( -\_•)</summary>
    <ul>
      <li> <code>/Week 2/main.ipynb</code> - Main full organized pipeline </li>
      <li> <code>/Week 2/proto.ipynb</code> - Just prototyping and slacking code </li>
      <li> <code>/Week 2/train.csv</code> - Train Data File </li>
      <li> <code>/Week 2/predict.py</code> - Final Code submitted for prediction </li>
      <li> <code>/Week 2/ensemble.pkl</code> - Final Saved Model </li>
    </ul>
  </details>

<br>

**To Run**, just:

- run `pip install -r requirements.txt
- place train & test data as `train.csv` or `test.csv` in the same folder as the code you will run
- run `python3 predict.py` if latest week, or `python3 Week<X>/predict.py`, and replace `<X>` with the week no.

As simple as that!

## Weeks

### Week 2

---

**Current Public/Private LB Rank:** _NA / NA_  
**Current Public/Private LB Score (F1):** _NA / NA_

(**Current Model**) _NONE_:

Just my initial thoughts yet. Nothing done yet

<br>

<details open>
  <summary><b>Updates 1 - Initial Thoughts (Dec 9th, 2026)</b></summary>
  <p>
    
    **Well for now**, the only thing I see, is there is quite a lot of samples, but barely any data each... Infact the only thing I have is the video and their unfocused times...
    So I guess I need to parse the video myself

    Will start with deterministic algorithms for now. I think that can do a lot well <3_<3

    I guess the Week 2 starts now!

  </p>
</details>

<br>
<br>

### Week 1

---

**Final Public/Private LB Rank:** _#6 / #5_  
**Final Public/Private LB Score (RMLSE):** _0.7267 / 0.6247_ (yes that much better)

(**Final Model**) _11-Model Multi-Family Ensemble_:

- 3 of Randomized `extra_trees=True` LightGBM (35.0% weight total)
- 3 of Soft-Ordinal Probability Density + Interaction Splines (26.5% weight total)
- 1 of HistGradientBoosting Model
- 2 of Non-Parametric Matern Kernel Ridge (12.0% weight total)
- 2 of Recording-Group Gated Experts (15.0% weight total)

Was very lazy and will try better for week 2....

<br>

<details>
  <summary><b>Updates 1 - First (Nov 25th, 2026)</b></summary>
  <p>

**Currently**, I just prototyped a simple Random Forest Regressor tuned with Grid Search CV, as the model.

_Best parameters found:_
`{'ccp_alpha': 0.0, 'max_depth': 12, 'min_samples_leaf': 10, 'min_samples_split': 10, 'n_estimators': 200}`

Really didn't do much EDA yet, but the main processing was:

- Separate input & output (last 3 columns) then training & validation (~10%)
- Dropped `project_id` column
- Parsed `author_account_age_years` & `` columns in min, mid and max
- Put One-Hot Encoders on all the discrete string columns

Next Steps:

- EDA (just for the show)
- Organizing and Documenting everything
- Trying out better and more trained models (well, main stuff)

</p>
</details>
  
<details open>
  <summary><b>Updates 2 - Final (Dec 9th, 2026)</b></summary>
  <p>

**Finally**, Really didn't do much and whatever I did, I did it lazily... -\_-

But at last, the model I ended with is an huge 11-Model Multi-Family Ensemble:

- 3 of Randomized `extra_trees=True` LightGBM (35.0% weight total)
- 3 of Soft-Ordinal Probability Density + Interaction Splines (26.5% weight total)
- 1 of HistGradientBoosting Model
- 2 of Non-Parametric Matern Kernel Ridge (12.0% weight total)
- 2 of Recording-Group Gated Experts (15.0% weight total)

Yes, quite complex.... but whatever.
And I clearly didn't put much effort in logging, as I did in the model... well am lazy

Also I used a lot of Statistics & Maths paired with experiments, specifically:

- Statistical Learning Theory / Empirical Risk Minimization
- Model Calibration & Distribution Shift Adaptation
- Resampling Methods
- Response Surface Methodology / Surrogate Optimization

Now obviously, I can't do all these alone.... I used a lot of AI to **learn** and act fast, but again not losing hold of what's happening and depending on it too much :)

_Anyway will try the best for Week 2 ;)_

</p>
</details>
