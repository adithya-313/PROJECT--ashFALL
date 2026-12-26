// File: ui/src/App.tsx
// Purpose: Reads the bank from the URL, keeps the URL and the bank list in step, and renders the routes from
// routes.ts inside the shared shell.

import { useEffect } from "react";

import { Route, Routes, useSearchParams } from "react-router";

import { AppShell } from "@/components/AppShell";
import { BankContextProvider } from "@/context/BankContext";
import { useBanks } from "@/hooks/useBanks";
import { readBankFromSearch, writeBankToSearch } from "@/lib/bank";
import { ROUTES } from "@/routes";
import { AccountPage } from "@/pages/AccountPage";
import { ActionsPage } from "@/pages/ActionsPage";
import { ApprovalsPage } from "@/pages/ApprovalsPage";
import { CasePage } from "@/pages/CasePage";
import { CasesPage } from "@/pages/CasesPage";
import { ExperimentPage } from "@/pages/ExperimentPage";
import { InsideModelPage } from "@/pages/InsideModelPage";
import { InvestigatePage } from "@/pages/InvestigatePage";
import { LivePage } from "@/pages/LivePage";
import { ModelPage } from "@/pages/ModelPage";
import { NotFoundPage } from "@/pages/NotFoundPage";
import { OpsPage } from "@/pages/OpsPage";
import { PastRunsPage } from "@/pages/PastRunsPage";
import { ProofPage } from "@/pages/ProofPage";
import { ShadowLogPage } from "@/pages/ShadowLogPage";
import { TracePage } from "@/pages/TracePage";
import { TracesPage } from "@/pages/TracesPage";

/** The console application. */
export function App() {
  const [searchParams, setSearchParams] = useSearchParams();
  const banks = useBanks();

  const knownBanks = banks.kind === "ready" ? banks.banks : [];
  const bank = readBankFromSearch(searchParams.toString(), knownBanks);

  // Once the bank list is known, make the URL say which bank is shown, so a copied link carries the selection.
  useEffect(() => {
    if (banks.kind !== "ready") {
      return;
    }
    if (searchParams.get("bank") !== bank) {
      setSearchParams(writeBankToSearch(searchParams.toString(), bank), { replace: true });
    }
  }, [banks, bank, searchParams, setSearchParams]);

  function selectBank(nextBank: string): void {
    setSearchParams(writeBankToSearch(searchParams.toString(), nextBank), { replace: true });
  }

  return (
    <BankContextProvider value={{ bank, banks, selectBank }}>
      <AppShell>
        <Routes>
          {ROUTES.map((route) => (
            <Route key={route.id} path={route.path} element={elementFor(route.id)} />
          ))}
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </AppShell>
    </BankContextProvider>
  );
}

/**
 * Returns the page component for a route id.
 *
 * @param routeId The id from routes.ts.
 * @returns The page, or the not-found page for an id the router does not know.
 */
function elementFor(routeId: string) {
  switch (routeId) {
    case "engine-live":
      return <LivePage />;
    case "engine-payment":
      return <InvestigatePage />;
    case "engine-cases":
      return <CasesPage />;
    case "engine-case":
      return <CasePage />;
    case "engine-traces":
      return <TracesPage />;
    case "engine-trace":
      return <TracePage />;
    case "engine-shadow-log":
      return <ShadowLogPage />;
    case "engine-account":
      return <AccountPage />;
    case "engine-actions":
      return <ActionsPage />;
    case "engine-approvals":
      return <ApprovalsPage />;
    case "engine-model":
      return <ModelPage />;
    case "engine-inside-model":
      return <InsideModelPage />;
    case "engine-ops":
      return <OpsPage />;
    case "testbed-experiment":
      return <ExperimentPage />;
    case "testbed-past-runs":
      return <PastRunsPage />;
    case "testbed-proof":
      return <ProofPage />;
    default:
      return <NotFoundPage />;
  }
}
