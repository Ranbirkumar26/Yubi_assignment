import { useState, type ReactNode } from "react";
import { api } from "./api";
import { useAsync } from "./hooks";
import { Book, BondDetail, Curves, Elasticity } from "./views";

type Tab = "book" | "bond" | "curves" | "elasticity";
const TABS: { id: Tab; label: string }[] = [
  { id: "book", label: "Book" },
  { id: "bond", label: "Bond" },
  { id: "curves", label: "Curves" },
  { id: "elasticity", label: "Elasticity" },
];

export function App(): ReactNode {
  const [tab, setTab] = useState<Tab>("book");
  const [bondId, setBondId] = useState<string | null>(null);
  const health = useAsync(api.health, []);
  return (
    <div className="shell">
      <nav aria-label="Sections">
        <h1>Bond desk</h1>
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
        <p className="muted foot">
          {health.data ? `${health.data.backend} backend, ${health.data.bonds} instruments` : "connecting"}
        </p>
      </nav>
      <main>
        {tab === "book" && (
          <Book
            onOpen={(id) => {
              setBondId(id);
              setTab("bond");
            }}
          />
        )}
        {tab === "bond" &&
          (bondId ? <BondDetail id={bondId} /> : <p className="muted">Open a bond from the Book first.</p>)}
        {tab === "curves" && <Curves />}
        {tab === "elasticity" && <Elasticity />}
      </main>
    </div>
  );
}
