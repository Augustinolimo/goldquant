//+------------------------------------------------------------------+
//| GoldCBDR - Central Bank Dealers Range sweep-and-return, gold.    |
//| Range: 14:00-20:00 New York. Trades London 02-05 and NY 07-10.   |
//| Strategy Tester or DEMO only. UNTESTED idea, not proven.         |
//+------------------------------------------------------------------+
#property strict
#property version "1.00"
#include <Trade/Trade.mqh>

input double InpRiskPct      = 1.0;   // Planned loss per trade, % of equity (max 2)
input double InpFixedLot     = 0.0;   // 0 = size by risk %. 0.01 = always 0.01 lot
input double InpDailyLossPct = 2.0;   // Stop for the day after this loss, %
input double InpRewardRisk   = 2.0;   // Target = this many times the stop distance
input double InpSweepSD      = 1.0;   // Price must reach this many range-widths outside
input double InpMaxRangeATR  = 0.5;   // Skip if range is wider than this share of daily ATR
input double InpMinRangeATR  = 0.1;   // Skip if range is narrower than this share
input bool   InpTrendFilter  = true;  // Trade only with the 200-day average
input int    InpServerMinusNY = 7;    // Broker server time minus New York time, hours
input long   InpMagic        = 20261231;

CTrade   trade;
int      hAtrDay, hAtrBar, hSma;
datetime lastBar = 0;

bool Allowed()
  {
   return MQLInfoInteger(MQL_TESTER) ||
          AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO;
  }

int OnInit()
  {
   if(!Allowed())
     {
      Print("Refused: this advisor runs on DEMO accounts only.");
      return INIT_FAILED;
     }
   if(InpRiskPct <= 0 || InpRiskPct > 2 || InpDailyLossPct <= 0 || InpRewardRisk <= 0 ||
      InpSweepSD <= 0 || InpFixedLot < 0 || InpFixedLot > 0.01)
      return INIT_PARAMETERS_INCORRECT;
   hAtrDay = iATR(_Symbol, PERIOD_D1, 14);
   hAtrBar = iATR(_Symbol, PERIOD_M15, 14);
   hSma    = iMA(_Symbol, PERIOD_D1, 200, 0, MODE_SMA, PRICE_CLOSE);
   if(hAtrDay == INVALID_HANDLE || hAtrBar == INVALID_HANDLE || hSma == INVALID_HANDLE)
      return INIT_FAILED;
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);
   return INIT_SUCCEEDED;
  }

double Value(int handle)
  {
   double v[1];
   return CopyBuffer(handle, 0, 1, 1, v) == 1 ? v[0] : 0;
  }

void CloseOurs()
  {
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic)
         trade.PositionClose(ticket);
     }
  }

double Floating(int &open)
  {
   double sum = 0;
   open = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic)
        {
         sum += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
         open++;
        }
     }
   return sum;
  }

// Closed result since "from", and whether a trade was already opened since "windowStart".
double Closed(datetime from, datetime windowStart, bool &usedWindow)
  {
   double sum = 0;
   usedWindow = false;
   if(!HistorySelect(from, TimeCurrent() + 60))
     {
      usedWindow = true;            // cannot check, so do not trade
      return 0;
     }
   for(int i = 0; i < HistoryDealsTotal(); i++)
     {
      ulong d = HistoryDealGetTicket(i);
      if(HistoryDealGetString(d, DEAL_SYMBOL) != _Symbol ||
         HistoryDealGetInteger(d, DEAL_MAGIC) != InpMagic)
         continue;
      if(HistoryDealGetInteger(d, DEAL_ENTRY) == DEAL_ENTRY_IN &&
         (datetime)HistoryDealGetInteger(d, DEAL_TIME) >= windowStart)
         usedWindow = true;
      sum += HistoryDealGetDouble(d, DEAL_PROFIT) + HistoryDealGetDouble(d, DEAL_SWAP) +
             HistoryDealGetDouble(d, DEAL_COMMISSION);
     }
   return sum;
  }

void OnTick()
  {
   if(!Allowed())
      return;
   datetime now = TimeCurrent();
   long shift = (long)InpServerMinusNY * 3600;
   datetime ny = (datetime)((long)now - shift);
   MqlDateTime t;
   TimeToStruct(ny, t);
   if(t.hour >= 14)                 // flat every afternoon, nothing held overnight
     {
      CloseOurs();
      return;
     }

   datetime bar = iTime(_Symbol, PERIOD_M15, 0);
   if(bar == 0 || bar == lastBar)
      return;
   lastBar = bar;

   bool london = t.hour >= 2 && t.hour < 5;
   bool newyork = t.hour >= 7 && t.hour < 10;
   if(!london && !newyork)
      return;

   long day = ((long)ny / 86400) * 86400;          // midnight, New York
   datetime from = (datetime)(day - 10 * 3600 + shift);
   datetime to   = (datetime)(day - 4 * 3600 + shift);
   MqlRates range[];
   int n = CopyRates(_Symbol, PERIOD_M15, from, to - 1, range);
   if(n < 18)                                      // incomplete range (e.g. Monday)
      return;
   double hi = range[0].high, lo = range[0].low;
   for(int i = 1; i < n; i++)
     {
      hi = MathMax(hi, range[i].high);
      lo = MathMin(lo, range[i].low);
     }
   double size = hi - lo;
   double atrDay = Value(hAtrDay), atrBar = Value(hAtrBar), sma = Value(hSma);
   if(atrDay <= 0 || atrBar <= 0 || sma <= 0 ||
      size > InpMaxRangeATR * atrDay || size < InpMinRangeATR * atrDay)
      return;

   int open = 0;
   double floating = Floating(open);
   bool used = false;
   datetime windowStart = (datetime)(day + (london ? 2 : 7) * 3600 + shift);
   double closed = Closed((datetime)(day + shift), windowStart, used);
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   if(open > 0 || used || closed + floating <= -equity * InpDailyLossPct / 100.0)
      return;

   // Signal: price has swept beyond the projected level and closed back inside it.
   MqlRates b[];
   ArraySetAsSeries(b, true);
   if(CopyRates(_Symbol, PERIOD_M15, 1, 1, b) != 1 || b[0].time < to)
      return;
   double upper = hi + InpSweepSD * size, lower = lo - InpSweepSD * size;
   bool sell = b[0].high >= upper && b[0].close < upper && b[0].close < b[0].open;
   bool buy  = b[0].low <= lower && b[0].close > lower && b[0].close > b[0].open;
   if(sell == buy)                                 // neither, or both
      return;
   double yesterday = iClose(_Symbol, PERIOD_D1, 1);
   if(InpTrendFilter && ((buy && yesterday <= sma) || (sell && yesterday >= sma)))
      return;

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double entry = buy ? ask : bid;
   double stop = buy ? b[0].low - 0.25 * atrBar : b[0].high + 0.25 * atrBar + (ask - bid);
   double dist = MathAbs(entry - stop);
   if((buy && stop >= entry) || (sell && stop <= entry) || dist < 3 * (ask - bid))
      return;
   double target = buy ? entry + InpRewardRisk * dist : entry - InpRewardRisk * dist;
   stop = NormalizeDouble(stop, _Digits);
   target = NormalizeDouble(target, _Digits);

   // Size from the stop: tighter stop, bigger position, same planned loss.
   ENUM_ORDER_TYPE type = buy ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   double oneLot = 0;
   if(!OrderCalcProfit(type, _Symbol, 1.0, entry, stop, oneLot) || oneLot >= 0)
      return;
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(step <= 0)
      return;
   double lots = equity * InpRiskPct / 100.0 / -oneLot;
   double margin = 0, freeMargin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
   if(!OrderCalcMargin(type, _Symbol, 1.0, entry, margin))
      return;
   if(InpFixedLot > 0)
      lots = InpFixedLot;           // ignores the risk %, the stop still applies
   if(margin > 0)
      lots = MathMin(lots, 0.5 * freeMargin / margin);   // never use over half of free margin
   lots = NormalizeDouble(MathFloor(MathMin(lots, maxLot) / step + 1e-8) * step, 8);
   if(lots < minLot)
     {
      Print("Setup found, but the account is too small for the minimum lot at this risk.");
      return;
     }
   PrintFormat("Planned loss at stop: %.2f (%.1f%% of equity)",
               -oneLot * lots, -oneLot * lots / equity * 100.0);
   bool sent = buy ? trade.Buy(lots, _Symbol, 0, stop, target, "CBDR")
                   : trade.Sell(lots, _Symbol, 0, stop, target, "CBDR");
   PrintFormat("%s %.2f lots  stop %.2f  target %.2f  range %.2f-%.2f  %s",
               buy ? "BUY" : "SELL", lots, stop, target, lo, hi,
               sent && trade.ResultRetcode() == TRADE_RETCODE_DONE ? "done" : "failed");
  }
//+------------------------------------------------------------------+
