from pathlib import Path
import numpy as np
import pandas as pd

# Accept common spelling variants. Check against the course dictionary before use.
aliases = {
    'Store':'store_id', 'Date':'date sales_date', 'Open':'is_open open planned_open open_flag',
    'Sales':'total_sales total_sales_cad sales_total', 'Customers':'customers customer_count',
    'Coffee':'coffee_sales coffee_sales_cad', 'Ice cream':'ice_cream_sales icecream_sales ice_cream_sales_cad',
    'Food':'food_sales food_sales_cad', 'Hours':'staff_hours labour_hours labor_hours',
    'Temperature':'temp_high_c high_temp_c temp_c tmax_c temperature_c max_temp_c daily_high_c',
    'Rain':'rain_mm precipitation_mm precip_mm rainfall_mm rain rainy is_rainy',
    'Holiday':'holiday_name holiday is_holiday', 'Festival':'event_name local_event event festival',
    'Session':'brock_session brock_term academic_session', 'Promotion':'promotion promo is_promo promo_flag is_promotion',
    'Name':'store_name name location', 'lat':'latitude lat', 'lon':'longitude lon lng'
}
groups = ['Holiday','Festival','Session','Promotion']
measures = ['Sales','Coffee','Ice cream','Food','Customers']

def read(kind, fields):
    frame = pd.read_csv(Path('data') / f'gull_grind_{kind}.csv')
    frame.columns = frame.columns.str.lower().str.strip()
    result = {}
    for field in fields:
        col = next((c for c in aliases[field].split() if c in frame), None)
        if not col:
            raise ValueError(f'Check the column for {field} in {kind}.csv')
        result[field] = frame[col]
    return pd.DataFrame(result)

def load():
    common = ['Store','Date','Open'] + groups
    history = read('daily_sales', common + measures + ['Hours','Temperature','Rain'])
    calendar = read('calendar_2026', common)
    stores = read('stores',['Store','Name','lat','lon'])
    for df in [history,calendar]:
        df['Date'] = pd.to_datetime(df.Date)
        df['Open'] = df.Open.astype(str).str.lower().map(
            {k:b for b,keys in [(True,'1 1.0 true yes open'),(False,'0 0.0 false no closed')] for k in keys.split()})
        if df.Open.isna().any() or df.duplicated(['Store','Date']).any() or df.Date.isna().any():
            raise ValueError('Check opening flags and store dates.')
        for field in groups:
            df[field] = df[field].fillna('None').astype(str)
        df['Promotion'] = df.Promotion.replace({'1':'Promotion','0':'Ordinary'})
    if (len(stores)!=5 or stores.Store.nunique()!=5 or set(calendar.Store)!=set(stores.Store)
        or len(calendar)!=1825 or not calendar.Date.dt.year.eq(2026).all()
        or calendar.Store.isna().any() or len(history)!=6438 or set(history.Store)!=set(stores.Store)):
        raise ValueError('Check the course file sizes, store IDs and calendar dates.')
    return history,calendar,stores

def forecast(history, calendar, summer=0):
    past = history[history.Open].copy()
    # Smooth daily weather across the region with a circular 29-day window.
    weather = history.groupby('Date')[['Temperature','Rain']].mean()
    weather['Rain'] = (weather.Rain > 0).where(weather.Rain.notna()).astype(float)
    normals = weather.groupby(weather.index.strftime('%m-%d')).mean()
    typical = normals.reindex(calendar.Date.dt.strftime('%m-%d').unique()).sort_index()
    typical = pd.concat([typical]*3).rolling(29,center=True,min_periods=1).mean().iloc[365:730]
    future = calendar.copy()
    for col in typical:
        future[col] = future.Date.dt.strftime('%m-%d').map(typical[col])
    future.loc[future.Date.dt.month.between(6,8),'Temperature'] += summer
    past['Rain'] = (past.Rain > 0).where(past.Rain.notna()).astype(float)
    future['Prediction'] = 0.0
    fits = {}
    for store, plan in future[future.Open].groupby('Store'):
        train = past[past.Store.eq(store)].dropna(subset=['Sales','Temperature','Rain'])
        if store in ['S01','S05']:
            train = train[train.Date.dt.year.eq(2025)]
        n = len(train)
        if n < 30:
            raise ValueError(f'Too few complete open days for {store}.')
        both = pd.concat([train,plan],ignore_index=True)
        d = both.Date.dt
        categories = both[groups].assign(month=d.month.astype(str),weekday=d.weekday.astype(str))
        x = pd.get_dummies(categories,dtype=float)
        x['temperature'] = (both.Temperature-15)/10
        x['heat'] = x.temperature.clip(lower=0)
        x['rain'] = both.Rain
        x['weekend_heat'] = x.heat * (d.weekday>=5)
        x = pd.concat([x,pd.get_dummies(d.year.clip(upper=2025),dtype=float)],axis=1)
        x['constant'] = 1.
        a = x.to_numpy()
        y = np.log1p(train.Sales.to_numpy())
        # Mild ridge penalty stabilizes rare events and correlated indicators.
        penalty = np.eye(a.shape[1])
        penalty[-1,-1] = 0
        coef = np.linalg.solve(a[:n].T @ a[:n] + penalty,a[:n].T @ y)
        residual = y-a[:n]@coef
        pred = np.maximum(0,np.exp(a@coef)*np.exp(residual).mean()-1)
        actual = train.Sales.to_numpy()
        fits[store] = 1-((actual-pred[:n])**2).sum()/max(1,((actual-actual.mean())**2).sum())
        # Carry half the recent traffic change forward, capped at five percent.
        traffic = train.groupby(train.Date.dt.year).Customers.mean()
        growth = 1.0 if len(traffic)==1 else 1 + np.clip((traffic[2025]/traffic[2024]-1)/2,-.05,.05)
        if store in ['S01','S05']:
            growth = 1.0  # Downtown shift and partial opening year distort growth.
        future.loc[plan.index,'Prediction'] = pred[n:]*growth*np.where(plan.Date>='2026-04-01',1.03,1)
    if not np.isfinite(future.Prediction).all():
        raise ValueError('Incomplete weather or sales estimates.')
    return future.Prediction.round(2), fits

if __name__ == '__main__':
    history, calendar, stores = load()
    values, fits = forecast(history,calendar)
    output = calendar[['Date','Store']].copy()
    output.columns = ['date','store_id']
    output['forecast_total_sales'] = values
    output.to_csv('forecast_2026.csv',index=False,float_format='%.2f')
    print('Historical R²',fits)
