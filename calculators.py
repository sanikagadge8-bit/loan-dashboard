# utils/calculators.py
import pandas as pd

def calculate_emi(principal, annual_rate, months):
    r = annual_rate / 12 / 100
    n = int(months)
    if r > 0:
        emi = (principal * r * (1 + r)**n) / ((1 + r)**n - 1)
    else:
        emi = principal / n
    balances, remaining = [], principal
    for _ in range(1, n+1):
        interest = remaining * r
        principal_paid = emi - interest
        remaining -= principal_paid
        balances.append(max(remaining, 0))
    return emi, balances

def generate_schedule(principal, annual_rate, months):
    r = annual_rate / 12 / 100
    n = int(months)
    if r > 0:
        emi = (principal * r * (1 + r)**n) / ((1 + r)**n - 1)
    else:
        emi = principal / n
    schedule, balance = [], principal
    for i in range(1, n+1):
        interest = balance * r
        principal_paid = emi - interest
        balance -= principal_paid
        schedule.append({
            "Month": i,
            "EMI": round(emi, 2),
            "Interest Paid": round(interest, 2),
            "Principal Paid": round(principal_paid, 2),
            "Remaining Balance": round(max(balance, 0), 2)
        })
    return pd.DataFrame(schedule)
