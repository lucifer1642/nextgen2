"use client";

import React, { useEffect, useState } from "react";
import { UserPlus } from "lucide-react";
import AppShell from "@/components/AppShell";
import { api } from "@/services/api";
import { User } from "@/types";
import {
  Alert,
  Badge,
  Button,
  Card,
  CardHeader,
  cn,
  inputClass,
  labelClass,
  PageHeader,
  tableClass,
  tdClass,
  theadClass,
  thClass,
  titleCase,
  trClass,
} from "@/components/ui";

export default function AdminPage() {
  const [users, setUsers] = useState<User[]>([]);
  const [logs, setLogs] = useState<any[]>([]);
  const [retentionDays, setRetentionDays] = useState(90);
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("Verification Officer");
  const [msg, setMsg] = useState<{ tone: "success" | "danger" | "brand"; text: string } | null>(null);

  const load = async () => {
    try {
      const [uRes, lRes] = await Promise.all([api.getUsers(), api.getAuditLogs()]);
      setUsers(uRes.users);
      setLogs(lRes.logs);
      setRetentionDays(lRes.retention_days);
    } catch (e: any) {
      setMsg({ tone: "danger", text: e.message || "Administrator access is required." });
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    try {
      await api.createUser({ email, full_name: fullName, password, role });
      setEmail("");
      setFullName("");
      setPassword("");
      setMsg({ tone: "success", text: `Account created for ${fullName}.` });
      load();
    } catch (err: any) {
      setMsg({ tone: "danger", text: err.message || "Could not create the account." });
    }
  };

  const toggleActive = async (u: User) => {
    await api.updateUser(u.id, { is_active: !u.is_active });
    load();
  };

  const saveRetention = async () => {
    await api.updateRetention(retentionDays);
    setMsg({ tone: "success", text: `Cases are now kept for ${retentionDays} days.` });
  };

  const fmtTime = (s: string) => {
    const d = new Date(s);
    return isNaN(d.getTime()) ? s : d.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
  };

  return (
    <AppShell>
      <div className="space-y-6">
        <PageHeader title="Admin and audit" description="Manage accounts, set how long case data is kept, and review the audit trail." />

        {msg && <Alert tone={msg.tone}>{msg.text}</Alert>}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[340px_1fr]">
          <Card>
            <CardHeader title="Create an account" />
            <form onSubmit={handleCreateUser} className="space-y-4 p-5">
              <div>
                <label htmlFor="u-name" className={labelClass}>Full name</label>
                <input id="u-name" type="text" required value={fullName} onChange={(e) => setFullName(e.target.value)} className={inputClass} />
              </div>
              <div>
                <label htmlFor="u-email" className={labelClass}>Email</label>
                <input id="u-email" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} className={inputClass} />
              </div>
              <div>
                <label htmlFor="u-pass" className={labelClass}>Initial password</label>
                <input id="u-pass" type="password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} className={inputClass} />
              </div>
              <div>
                <label htmlFor="u-role" className={labelClass}>Role</label>
                <select id="u-role" value={role} onChange={(e) => setRole(e.target.value)} className={inputClass}>
                  <option value="Verification Officer">Verification Officer</option>
                  <option value="Reviewer">Reviewer</option>
                  <option value="Administrator">Administrator</option>
                </select>
              </div>
              <Button type="submit" className="w-full">
                <UserPlus className="h-4 w-4" />
                Create account
              </Button>
            </form>
          </Card>

          <Card className="overflow-hidden">
            <CardHeader
              title="Users"
              description={`${users.length} accounts`}
              action={
                <div className="flex items-center gap-2">
                  <label htmlFor="retention" className="text-[13px] text-zinc-500">Keep cases for</label>
                  <input id="retention" type="number" min={1} value={retentionDays} onChange={(e) => setRetentionDays(Number(e.target.value))} className={cn(inputClass, "h-8 w-20")} />
                  <span className="text-[13px] text-zinc-500">days</span>
                  <Button size="sm" variant="secondary" onClick={saveRetention}>Save</Button>
                </div>
              }
            />
            <div className="overflow-x-auto">
              <table className={tableClass}>
                <thead className={theadClass}>
                  <tr>
                    <th className={thClass}>Name</th>
                    <th className={thClass}>Email</th>
                    <th className={thClass}>Role</th>
                    <th className={thClass}>Status</th>
                    <th className={cn(thClass, "text-right")}>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {users.map((u) => (
                    <tr key={u.id} className={trClass}>
                      <td className={cn(tdClass, "font-medium text-zinc-900")}>{u.full_name}</td>
                      <td className={cn(tdClass, "text-zinc-600")}>{u.email}</td>
                      <td className={tdClass}>
                        <Badge tone={u.role === "Administrator" ? "brand" : "neutral"}>{u.role}</Badge>
                      </td>
                      <td className={tdClass}>
                        <Badge tone={u.is_active ? "success" : "neutral"} dot>{u.is_active ? "Active" : "Disabled"}</Badge>
                      </td>
                      <td className={cn(tdClass, "text-right")}>
                        <Button size="sm" variant="ghost" onClick={() => toggleActive(u)}>
                          {u.is_active ? "Disable" : "Enable"}
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        <Card className="overflow-hidden">
          <CardHeader title="Audit log" description="Who did what and when. Document contents and passwords are never logged." />
          <div className="max-h-[420px] overflow-auto">
            <table className={tableClass}>
              <thead className={cn(theadClass, "sticky top-0 z-10 bg-zinc-50")}>
                <tr>
                  <th className={thClass}>Time</th>
                  <th className={thClass}>Actor</th>
                  <th className={thClass}>Action</th>
                  <th className={thClass}>Resource</th>
                  <th className={thClass}>Details</th>
                </tr>
              </thead>
              <tbody>
                {logs.map((l) => (
                  <tr key={l.id} className={trClass}>
                    <td className={cn(tdClass, "whitespace-nowrap text-zinc-500 tabular")}>{fmtTime(l.created_at)}</td>
                    <td className={tdClass}>{l.user_email || "System"}</td>
                    <td className={tdClass}>
                      <span className="font-mono text-[12px] text-zinc-800">{l.action}</span>
                    </td>
                    <td className={cn(tdClass, "text-zinc-600")}>
                      {titleCase(l.resource_type)}
                      {l.resource_id ? <span className="ml-1 font-mono text-[11px] text-zinc-400">{l.resource_id}</span> : null}
                    </td>
                    <td className={cn(tdClass, "text-zinc-500")}>{l.details || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </AppShell>
  );
}
