import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, tokenStore } from "./api";
import type { AppConfig, User } from "./types";

interface AuthState {
  user: User | null;
  config: AppConfig | null;
  loading: boolean;
  signIn: (token: string, user?: User | null) => Promise<void>;
  signOut: () => void;
  refresh: () => Promise<void>;
  setUser: (u: User) => void;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    if (!tokenStore.get()) return setUser(null);
    try {
      setUser(await api.get<User>("/auth/me"));
    } catch {
      tokenStore.set(null);
      setUser(null);
    }
  }, []);

  useEffect(() => {
    Promise.all([api.get<AppConfig>("/config").then(setConfig).catch(() => undefined), refresh()]).finally(() => setLoading(false));
  }, [refresh]);

  const signIn = useCallback(async (token: string, u?: User | null) => {
    tokenStore.set(token);
    if (u) setUser(u);
    else await refresh();
  }, [refresh]);

  const signOut = useCallback(() => {
    tokenStore.set(null);
    setUser(null);
  }, []);

  return (
    <AuthContext.Provider value={{ user, config, loading, signIn, signOut, refresh, setUser }}>{children}</AuthContext.Provider>
  );
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
