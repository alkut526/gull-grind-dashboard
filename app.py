import pandas as pd
import streamlit as st
import plotly.express as px
from model import load, forecast, measures

st.set_page_config(page_title='Gull & Grind',layout='wide')
st.title('Gull & Grind  /  Niagara')
try:
    h,c,s = load()
except (FileNotFoundError,ValueError) as err:
    st.warning('Add all three course CSVs to data/ and check their headings. '+str(err))
    st.stop()
names = s.set_index('Store').Name.to_dict()
page = st.sidebar.radio('Explore',['Overview','Trends','Patterns','Weather','Efficiency','2026 forecast','About the data'])
st.header(page)
ids = st.sidebar.multiselect('Stores',list(names),default=list(names),format_func=names.get)
if not ids:
    st.info('Choose at least one store.')
    st.stop()
h = h[h.Store.isin(ids)].copy() if page!='2026 forecast' else h
if page=='About the data':
    st.write(f'{len(h):,} store-days including {(~h.Open).sum():,} closures across the selected stores.')
    st.table(h[measures+['Hours','Temperature','Rain']].isna().sum().to_frame('Missing observations'))
    st.write('Closed days contribute zero sales and are excluded from averages. Totals omit missing observations. Ratios use matched records with positive denominators. Blank holiday and event fields mean None. The model skips incomplete sales and weather records.')
    st.stop()

def chart(data,x,y,title,units,caption,kind='bar',color='Shop'):
    fig = getattr(px,kind)(data,x=x,y=y,color=color,labels={y:units},
                          color_discrete_sequence=['#14655c','#bf5b31','#405b9e','#976491','#99801f'])
    if kind=='bar':
        fig.update_layout(barmode='group')
    if kind=='scatter':
        fig.update_traces(marker_opacity=.35)
    st.subheader(title)
    st.plotly_chart(fig,use_container_width=True)
    st.caption(caption)

if page=='2026 forecast':
    change = st.slider('June–August temperature change (°C)',-5,5,0)
    values,fit = forecast(h,c,change)
    st.caption('Typical temperatures and rain frequencies use nearby calendar dates from 2022–25. A single 3% multiplier applies from April 1 on top of 2025 price levels.')
    actual = h[h.Date.dt.year.eq(2025)][['Store','Date','Sales']]
    combined = pd.concat([actual,c.assign(Sales=values)[['Store','Date','Sales']]])
    combined = combined[combined.Store.isin(ids)].copy()
    period = st.radio('Compare by',['Month','Week'],horizontal=True)
    combined[period] = combined.Date.dt.month
    if period=='Week':
        combined[period] = [(day.dayofyear-1+pd.Timestamp(day.year,1,1).weekday())//7+1 for day in combined.Date]
    combined['Series'] = combined.Date.dt.year.map({2025:'2025 actual',2026:'2026 forecast'})
    totals = combined.groupby([period,'Series']).Sales.sum(min_count=1).reset_index()
    chart(totals,period,'Sales','Selected stores · actual and projected sales','Sales (CAD)','Compare the same period across years. Weeks start Monday and end weeks are partial.','line','Series')
    st.dataframe(combined.assign(Shop=combined.Store.map(names)).pivot_table(index=['Shop',period],columns='Series',values='Sales',aggfunc='sum').style.format('${:,.2f}'))
    st.subheader('Historical fit')
    st.table(pd.DataFrame({'Shop':[names[i] for i in ids],'R²':[round(fit[i],3) for i in ids]}))
    st.caption('An R² of 0.80 means the model explains 80% of historical daily sales variation. Future accuracy can differ.')
    st.stop()

lo,hi = h.Date.min().date(),h.Date.max().date()
dates = st.sidebar.date_input('History',(max(lo,pd.Timestamp('2025-01-01').date()),hi),min_value=lo,max_value=hi)
if len(dates)!=2:
    st.stop()
start,end = map(pd.Timestamp,dates)
h['Shop'] = h.Store.map(names)
data = h[h.Date.between(start,end)].copy()
opened = data[data.Open].copy()
if page in ['Trends','Patterns','Weather']:
    m = st.sidebar.selectbox('Measure',measures)
    unit = 'Customers (people)' if m=='Customers' else m+' (CAD)'
if page=='Overview':
    def metrics(frame):
        def ratio(a,b):
            valid = frame.dropna(subset=[a,b])
            valid = valid[valid[b]>0]
            return valid[a].sum()/valid[b].sum() if len(valid) else None
        return [frame.Sales.sum(min_count=1),frame.Customers.sum(min_count=1),ratio('Sales','Customers'),ratio('Customers','Hours')]
    year = pd.DateOffset(years=1)
    previous = h[h.Date.between(start-year,end-year)]
    for col,label,v,p in zip(st.columns(4),['Sales (CAD)','Customers','CAD per customer','Customers per staff hour'],metrics(data),metrics(previous)):
        col.metric(label,f'{v:,.2f}' if pd.notna(v) else '—',f'{v/p-1:+.1%}' if pd.notna(v) and pd.notna(p) and p else None)
    st.caption('Changes compare the selected dates with available records one year earlier. New openings can change the comparison.')
    st.map(s[s.Store.isin(ids)][['lat','lon']])
    st.caption('Each point marks one selected shop in Niagara.')
elif page=='Trends':
    freq = st.radio('Time interval',['Day','Week','Month'],horizontal=True)
    data[freq] = data.Date.dt.to_period(dict(Day='D',Week='W-SUN',Month='M')[freq]).dt.start_time
    chart(data.groupby([freq,'Shop'])[m].sum(min_count=1).reset_index(),freq,m,'Sales and traffic over time',unit,'Each line totals one shop’s recorded activity for each period.','line')
elif opened.empty:
    st.info('Choose dates that include open days.')
elif page=='Patterns':
    opened['Weekday'] = opened.Date.dt.strftime('%u %a')
    opened['Month'] = opened.Date.dt.strftime('%m %b')
    key = st.selectbox('Compare open days by',['Weekday','Month','Holiday','Festival','Session'])
    chart(opened.groupby([key,'Shop'])[m].mean().reset_index(),key,m,'Average open day',unit+' per open day','Taller bars indicate a higher daily average for that group.')
elif page=='Weather':
    opened['Temperature (°C)'] = opened.Temperature
    chart(opened,'Temperature (°C)',m,'Temperature and demand',unit,'Each point represents one open day at one shop.','scatter')
    rain = opened.dropna(subset=['Rain']).copy()
    rain['Conditions'] = rain.Rain.gt(0).map({True:'Rain or snow',False:'Dry'})
    chart(rain.groupby(['Conditions','Shop'])[m].mean().reset_index(),'Conditions',m,'Precipitation versus dry weather',unit+' per open day','Compare a shop’s bars to see how precipitation coincides with demand.')
else:
    opened['Month'] = opened.Date.dt.to_period('M').dt.start_time
    for a,b,label in [('Sales','Customers','CAD per customer'),('Customers','Hours','Customers per staff hour')]:
        valid = opened[opened[b]>0].dropna(subset=[a,b])
        ratios = valid.groupby(['Month','Shop'])[[a,b]].sum().reset_index()
        ratios['Rate'] = ratios[a]/ratios[b]
        chart(ratios,'Month','Rate',label,label,'Each point divides monthly totals from days with both measures available.','line')
    day = st.selectbox('Compare promotions on',list(pd.date_range('2025-01-06',periods=7).day_name()))
    sample = opened[opened.Date.dt.day_name()==day]
    chart(sample.groupby(['Promotion','Shop']).Sales.mean().reset_index(),'Promotion','Sales','Average '+day+' sales','CAD per open day','Compare promotions with ordinary days within each shop. Seasonal differences can also affect sales.')
